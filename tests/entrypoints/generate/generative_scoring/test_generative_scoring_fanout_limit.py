# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generative scoring must reject an oversized items or label list.

One ``POST /generative_scoring`` body is tokenized into one prompt per item
and ``next_token_label_reads`` starts one engine ``generate`` per prompt.
``items`` and ``label_token_ids`` have no maximum, and the default scheduler
leaves ``max_num_queued_reqs`` unset, so ``check_admission`` does not stop
the fan-out.

These tests are the bound: more items than ``VLLM_MAX_COMPLETION_PROMPTS``
(the cap already used for ``/v1/completions`` fan-out) or more label ids than
``MAX_LOGPROB_TOKEN_IDS`` must be rejected before any item is tokenized and
before any engine generation starts. They fail while that work still runs.

Pooling ``/score``, ``/rerank``, and ``/embed`` also expand an unbounded list
into engine jobs, but they do not use this handler and are not covered here.
Structured decisions already caps ``questions`` at 200 before
``next_token_label_reads``.
"""

from argparse import Namespace
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

import vllm.envs as envs
from vllm.config.scheduler import SchedulerConfig
from vllm.entrypoints.generate.generative_scoring.serving import (
    GenerativeScoringRequest,
    GenerativeScoringResponse,
    ServingGenerativeScoring,
)
from vllm.entrypoints.launchers.app import build_app
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS
from vllm.v1.engine.async_llm import AsyncLLM

pytestmark = pytest.mark.skip_global_cleanup

# Same per-request fan-out ceiling as /v1/completions. Default is 1024.
MAX_ITEMS = envs.VLLM_MAX_COMPLETION_PROMPTS
# Engine hard cap on logprob_token_ids, checked only after prompts are built.
MAX_LABELS = MAX_LOGPROB_TOKEN_IDS

MODEL_NAME = "generative-scoring-fanout"


@dataclass
class _ModelConfig:
    max_model_len: int = 128
    vocab_size: int = 1_000_000

    def get_vocab_size(self) -> int:
        return self.vocab_size


class _Tokenizer:
    def __init__(self) -> None:
        self.encoded: list[str] = []

    def encode(
        self,
        text: str,
        truncation: bool | None = None,
        max_length: int | None = None,
        add_special_tokens: bool = True,
    ) -> list[int]:
        self.encoded.append(text)
        return [ord(char) for char in text] or [0]


class _Renderer:
    def __init__(self, tokenizer: _Tokenizer) -> None:
        self.tokenizer = tokenizer


class _Engine:
    """Runs the real default admission check and records generate calls.

    ``generate`` stands in for ``AsyncLLM.generate``. That method awaits
    ``add_request``, which registers the request with the output processor
    and sends it to the engine core. A call that reaches this method has
    already passed admission and prompt building.
    """

    def __init__(self) -> None:
        self.scheduler_config = SchedulerConfig.default_factory()
        self.admission_stats = None
        self.logger_manager = None
        self.model_config = _ModelConfig()
        self.renderer = _Renderer(_Tokenizer())
        self.input_processor = object()
        self.errored = False
        self.dead_error = RuntimeError("engine dead")
        self.generate_calls: list[tuple[object, str]] = []

    def get_num_unfinished_requests(self) -> int:
        return 0

    def get_num_queued_tokens(self) -> int:
        return 0

    def check_admission(self, n: int = 1, request_id: str | None = None) -> None:
        AsyncLLM.check_admission(self, n, request_id)

    def _record_admission_rejection(self, reason: str) -> None:
        AsyncLLM._record_admission_rejection(self, reason)

    async def generate(self, prompt, sampling_params, request_id, **kwargs):
        self.generate_calls.append((prompt, request_id))
        label_ids = list(sampling_params.logprob_token_ids or [])
        logprobs = {token_id: Logprob(logprob=-0.2, rank=1) for token_id in label_ids}
        output = CompletionOutput(
            index=0,
            text="",
            token_ids=[label_ids[0]] if label_ids else [1],
            cumulative_logprob=-0.2,
            logprobs=[logprobs],
            finish_reason="length",
        )
        yield RequestOutput(
            request_id=request_id,
            prompt=None,
            prompt_token_ids=list(prompt["prompt_token_ids"]),
            prompt_logprobs=None,
            outputs=[output],
            finished=True,
        )


def _serving(engine: _Engine) -> ServingGenerativeScoring:
    models = OpenAIServingModels(
        engine_client=engine,
        base_model_paths=[BaseModelPath(name=MODEL_NAME, model_path=MODEL_NAME)],
    )
    return ServingGenerativeScoring(engine, models, request_logger=None)


def _app(engine: _Engine):
    args = Namespace(
        disable_fastapi_docs=False,
        enable_offline_docs=False,
        root_path="",
        allowed_origins=["*"],
        allow_credentials=False,
        allowed_methods=["*"],
        allowed_headers=["*"],
        api_key=None,
        enable_request_id_headers=False,
        enable_fault_tolerance=False,
        middleware=[],
        log_error_stack=False,
    )
    app = build_app(args, supported_tasks=("generate",))
    app.state.log_stats = False
    app.state.serving_generative_scoring = _serving(engine)
    return app


def _assert_no_engine_work(engine: _Engine) -> None:
    assert engine.renderer.tokenizer.encoded == [], (
        f"tokenized {len(engine.renderer.tokenizer.encoded)} strings before rejection"
    )
    assert engine.generate_calls == [], (
        f"started {len(engine.generate_calls)} engine generations before rejection"
    )


async def _score(engine: _Engine, body: dict):
    request = GenerativeScoringRequest.model_validate(body)
    return await _serving(engine).create_generative_scoring(request, None)


@pytest.mark.asyncio
async def test_short_request_builds_one_prompt_per_item():
    """A two-item request still scores, one generation per item."""
    engine = _Engine()
    result = await _score(
        engine,
        {
            "query": "q",
            "items": ["a", "b"],
            "label_token_ids": [1],
        },
    )

    assert isinstance(result, GenerativeScoringResponse)
    assert [prompt["prompt_token_ids"] for prompt, _ in engine.generate_calls] == [
        [ord("q"), ord("a")],
        [ord("q"), ord("b")],
    ]
    assert len(result.data) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {
            "query": "q",
            "items": ["x"] * (MAX_ITEMS + 1),
            "label_token_ids": [1],
        },
        {
            "query": [1],
            "items": [[1]] * (MAX_ITEMS + 1),
            "label_token_ids": [1],
        },
        {
            "query": [1],
            "items": [[2] * 64] * (MAX_ITEMS + 1),
            "label_token_ids": [1],
        },
        {
            "query": "q",
            "items": ["x"],
            "label_token_ids": list(range(1, MAX_LABELS + 2)),
        },
    ],
    ids=[
        "string_items",
        "token_id_items",
        "long_token_id_items",
        "label_token_ids",
    ],
)
async def test_oversized_body_rejected_before_tokenization(body: dict):
    """Oversized items or label ids never reach tokenization or generate."""
    engine = _Engine()
    try:
        result = await _score(engine, body)
    except Exception:
        _assert_no_engine_work(engine)
        return

    _assert_no_engine_work(engine)
    assert isinstance(result, ErrorResponse)


def _post(engine: _Engine, body: dict):
    app = _app(engine)
    with TestClient(app, raise_server_exceptions=False) as client:
        return client.post("/generative_scoring", json=body)


def test_generate_server_mounts_generative_scoring():
    """Text-generation servers register POST /generative_scoring."""
    response = _post(
        _Engine(),
        {"query": "q", "items": ["a"], "label_token_ids": [1]},
    )
    assert response.status_code == 200
    assert len(response.json()["data"]) == 1


@pytest.mark.parametrize(
    "body",
    [
        {
            "query": "q",
            "items": ["x"] * (MAX_ITEMS + 1),
            "label_token_ids": [1],
        },
        {
            "query": [1],
            "items": [[2] * 64] * (MAX_ITEMS + 1),
            "label_token_ids": [1],
        },
        {
            "query": "q",
            "items": ["x"],
            "label_token_ids": list(range(1, MAX_LABELS + 2)),
        },
    ],
    ids=["string_items", "long_token_id_items", "label_token_ids"],
)
def test_http_oversized_body_rejected_before_engine_work(body: dict):
    """The mounted route rejects the JSON body before engine work starts."""
    engine = _Engine()
    response = _post(engine, body)

    _assert_no_engine_work(engine)
    assert response.status_code in {400, 413, 422, 503}
