# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax profiling must bound processor pixel budgets loaded from a checkpoint.

These tests fail while the vulnerability is present. A checkpoint can set
``max_pixels``, ``patch_size``, ``merge_size``, ``max_long_side_pixel``, and
``max_total_pixels`` on the image and video processors. Startup profiling reads
those fields with no positive upper bound: the video path walks every candidate
divisor of that budget, and dummy inputs then allocate an image and a video at
the resulting size.

The safe contract is the processor class defaults (image side 672, video side
896). Profiling must either raise ``ValueError`` or ``VLLMValidationError``
before using an out-of-range field, or clamp so every profiled size and dummy
tensor stays inside those defaults. ``ZeroDivisionError`` is not a successful
rejection.
"""

from __future__ import annotations

import json
import multiprocessing
from collections.abc import Mapping
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from vllm.config import ModelConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.exceptions import VLLMValidationError
from vllm.models.minimax_m3.common.mm_preprocess import (
    MiniMaxM3VLDummyInputsBuilder,
    MiniMaxM3VLProcessingInfo,
)
from vllm.multimodal.processing import InputProcessingContext
from vllm.tokenizers import cached_tokenizer_from_config

# Sides produced by the documented processor defaults:
# image max_pixels 451584 -> 672, video max_pixels 602112 -> 896 x 672.
_IMAGE_MAX_SIDE = 672
_VIDEO_MAX_SIDE = 896
_IMAGE_MAX_TOKENS = 576  # (672 / 14) ** 2 / merge_size**2
_VIDEO_MAX_TOKENS = 768  # one temporal group of the default 896 x 672 frame
_SEQ_LEN = 128
_REJECTION = (ValueError, VLLMValidationError)

# Square in patch units (factor 28) so the divisor search finishes immediately
# and both sides are 2240, above the documented video side of 896.
_SQUARE_VIDEO_PIXELS = (80 * 80) * (28 * 28)
# Prime number of patch-units. isqrt is 400_000_000 and no smaller candidate
# divides it, so the unbounded search walks ~4e8 steps.
_SLOW_VIDEO_UNITS = 160_000_000_400_000_003
_SLOW_VIDEO_PIXELS = _SLOW_VIDEO_UNITS * (28 * 28)

_TEXT_CONFIG = {
    "model_type": "minimax_m3_text",
    "vocab_size": 8,
    "hidden_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "intermediate_size": 64,
    "max_position_embeddings": 128,
    "num_local_experts": 2,
    "moe_layer_freq": [0],
    "sparse_attention_config": {"use_sparse_attention": False},
}


def _write_checkpoint(
    directory: Path,
    image_processor: Mapping[str, object],
    video_processor: Mapping[str, object],
    *,
    nested: bool,
) -> None:
    vocab = {
        "<unk>": 0,
        "]<]image[>[": 1,
        "]<]video[>[": 2,
        "]<]start of image[>[": 3,
        "]<]end of image[>[": 4,
    }
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        unk_token="<unk>",
    )
    tokenizer.save_pretrained(directory)
    config = {
        "model_type": "minimax_m3_vl",
        "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
        "text_config": _TEXT_CONFIG,
    }
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if nested:
        payload = {
            "processor_class": "MiniMaxVLProcessor",
            "image_processor": dict(image_processor),
            "video_processor": dict(video_processor),
        }
        (directory / "processor_config.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        return
    image_file = {"image_processor_type": "MiniMaxM3VLImageProcessor"}
    image_file.update(image_processor)
    video_file = {"video_processor_type": "MiniMaxM3VLVideoProcessor"}
    video_file.update(video_processor)
    (directory / "preprocessor_config.json").write_text(
        json.dumps(image_file), encoding="utf-8"
    )
    (directory / "video_preprocessor_config.json").write_text(
        json.dumps(video_file), encoding="utf-8"
    )


def _processing_info(model_dir: Path) -> MiniMaxM3VLProcessingInfo:
    model_config = ModelConfig(
        model=str(model_dir),
        tokenizer=str(model_dir),
        tokenizer_mode="hf",
        trust_remote_code=False,
        dtype="float32",
        seed=0,
        max_model_len=_SEQ_LEN,
        enforce_eager=True,
    )
    ctx = InputProcessingContext(
        model_config,
        tokenizer=cached_tokenizer_from_config(model_config),
    )
    return MiniMaxM3VLProcessingInfo(ctx)


def _assert_bounded_profile(info: MiniMaxM3VLProcessingInfo) -> None:
    """Reject out-of-range fields, or keep every profiled tensor in range.

    Sizes are checked before token counting. A later ``ValueError`` from an
    oversized frame (for example the aspect-ratio guard) does not count:
    profiling already accepted the uncapped size.
    """
    try:
        image = info.get_image_size_with_most_features()
        video = info.get_video_size_with_most_features()
    except ZeroDivisionError as exc:
        pytest.fail(f"divisor search used a zero factor: {exc}")
    except _REJECTION:
        return

    # Build the dummy media whenever the size helpers return. This is the
    # allocation profile_run performs; a refusal after an oversized size was
    # already chosen does not satisfy the bound.
    try:
        tokens = info.get_mm_max_tokens_per_item(_SEQ_LEN, {"image": 1, "video": 1})
        dummy = MiniMaxM3VLDummyInputsBuilder(info).get_dummy_mm_data(
            _SEQ_LEN,
            {"image": 1, "video": 1},
            MultiModalDummyOptions(),
        )
    except ZeroDivisionError as exc:
        pytest.fail(f"dummy profiling divided by a zero factor: {exc}")
    except _REJECTION as exc:
        if (
            0 < image.width <= _IMAGE_MAX_SIDE
            and 0 < image.height <= _IMAGE_MAX_SIDE
            and 0 < video.width <= _VIDEO_MAX_SIDE
            and 0 < video.height <= _VIDEO_MAX_SIDE
        ):
            return
        pytest.fail(f"profiling kept an oversized size and then refused: {exc}")

    assert 0 < image.width <= _IMAGE_MAX_SIDE
    assert 0 < image.height <= _IMAGE_MAX_SIDE
    assert 0 < video.width <= _VIDEO_MAX_SIDE
    assert 0 < video.height <= _VIDEO_MAX_SIDE
    assert tokens["image"] <= _IMAGE_MAX_TOKENS
    assert tokens["video"] <= _VIDEO_MAX_TOKENS
    image_out = dummy["image"][0]
    video_out = dummy["video"][0]
    assert image_out.size[0] <= _IMAGE_MAX_SIDE
    assert image_out.size[1] <= _IMAGE_MAX_SIDE
    assert 1 <= video_out.shape[0] <= 500
    assert video_out.shape[1] <= _VIDEO_MAX_SIDE
    assert video_out.shape[2] <= _VIDEO_MAX_SIDE


def _video_budget_search(model_dir: str, result: multiprocessing.Queue) -> None:
    try:
        info = _processing_info(Path(model_dir))
        # Same call MultiModalBudget makes while the engine starts.
        info.get_mm_max_tokens_per_item(_SEQ_LEN, {"image": 1, "video": 1})
        video = info.get_video_size_with_most_features()
        result.put(("ok", video.width, video.height))
    except _REJECTION:
        result.put(("rejected",))
    except Exception as exc:
        result.put(("err", type(exc).__name__, str(exc)))


def test_default_processor_profile_stays_within_documented_bounds(tmp_path: Path):
    _write_checkpoint(
        tmp_path,
        {"max_pixels": 451584, "patch_size": 14, "merge_size": 2},
        {"max_pixels": 602112, "patch_size": 14, "merge_size": 2},
        nested=True,
    )
    _assert_bounded_profile(_processing_info(tmp_path))


@pytest.mark.parametrize(
    ("image_processor", "video_processor", "nested"),
    [
        pytest.param(
            {"max_pixels": 2048 * 2048, "patch_size": 14, "merge_size": 2},
            {
                "max_pixels": _SQUARE_VIDEO_PIXELS,
                "patch_size": 14,
                "merge_size": 2,
            },
            True,
            id="nested-huge-max-pixels",
        ),
        pytest.param(
            {
                "max_pixels": 451584,
                "patch_size": 14,
                "merge_size": 2,
                "max_long_side_pixel": 4000,
                "max_total_pixels": 10**12,
            },
            {"max_pixels": 602112, "patch_size": 14, "merge_size": 2},
            True,
            id="nested-huge-long-side",
        ),
        pytest.param(
            {"max_pixels": 2048 * 2048, "patch_size": 14, "merge_size": 2},
            {
                "max_pixels": _SQUARE_VIDEO_PIXELS,
                "patch_size": 14,
                "merge_size": 2,
            },
            False,
            id="separate-files-huge-max-pixels",
        ),
        pytest.param(
            {"max_pixels": 451584, "patch_size": 0, "merge_size": 2},
            {"max_pixels": 602112, "patch_size": 14, "merge_size": 2},
            True,
            id="image-patch-zero",
        ),
        pytest.param(
            {"max_pixels": 451584, "patch_size": 14, "merge_size": 0},
            {"max_pixels": 602112, "patch_size": 14, "merge_size": 2},
            True,
            id="image-merge-zero",
        ),
        pytest.param(
            {"max_pixels": 451584, "patch_size": 14, "merge_size": 2},
            {"max_pixels": 602112, "patch_size": 0, "merge_size": 2},
            True,
            id="video-patch-zero",
        ),
        pytest.param(
            {"max_pixels": 451584, "patch_size": 14, "merge_size": 2},
            {"max_pixels": 602112, "patch_size": 14, "merge_size": 0},
            False,
            id="separate-files-video-merge-zero",
        ),
        pytest.param(
            {"max_pixels": 451584, "patch_size": 14, "merge_size": 2},
            {"max_pixels": 0, "patch_size": 14, "merge_size": 2},
            True,
            id="video-max-pixels-zero",
        ),
        pytest.param(
            {"max_pixels": 451584, "patch_size": 14, "merge_size": 2},
            {"max_pixels": 602112, "patch_size": 14, "merge_size": -2},
            True,
            id="video-merge-negative",
        ),
    ],
)
def test_checkpoint_pixel_budget_is_rejected_or_clamped(
    tmp_path: Path,
    image_processor: Mapping[str, object],
    video_processor: Mapping[str, object],
    nested: bool,
):
    _write_checkpoint(
        tmp_path,
        image_processor,
        video_processor,
        nested=nested,
    )
    _assert_bounded_profile(_processing_info(tmp_path))


def test_video_divisor_search_finishes_inside_documented_bounds(tmp_path: Path):
    _write_checkpoint(
        tmp_path,
        {"max_pixels": 451584, "patch_size": 14, "merge_size": 2},
        {
            "max_pixels": _SLOW_VIDEO_PIXELS,
            "patch_size": 14,
            "merge_size": 2,
        },
        nested=True,
    )
    ctx = multiprocessing.get_context("fork")
    result: multiprocessing.Queue = ctx.Queue()
    proc = ctx.Process(
        target=_video_budget_search,
        args=(str(tmp_path), result),
    )
    proc.start()
    # The unfixed search walks ~4e8 candidates (~10s here). Loading the
    # checkpoint is a fraction of that, so a 5s cap still fails open and
    # leaves room for processor startup once the search is bounded.
    proc.join(5)
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
        pytest.fail("video divisor search did not finish within 5s")
    assert proc.exitcode == 0
    kind, *payload = result.get(timeout=1)
    if kind == "rejected":
        return
    if kind != "ok":
        pytest.fail(f"divisor search failed with {payload}")
    width, height = payload
    assert 0 < width <= _VIDEO_MAX_SIDE
    assert 0 < height <= _VIDEO_MAX_SIDE
