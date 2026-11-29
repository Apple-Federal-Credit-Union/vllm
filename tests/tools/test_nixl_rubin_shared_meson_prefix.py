# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Rubin NIXL builder must not run a Meson planted in its shared prefix.

``tools/build_nixl_with_torch215_for_rubin.py`` installs Meson with
``pip install --upgrade --target`` into ``/tmp/nixl_build_tools`` and then
puts that directory's ``bin`` first on ``PATH`` and the directory first on
``PYTHONPATH`` for the NIXL wheel build. Another local user can create that
directory first. These tests drive ``build_and_install_prerequisites`` and
fail while that user's Meson is what the wheel build executes.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import os
import pwd
import shlex
import shutil
import subprocess
import textwrap
import traceback
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILDER_PATH = REPO_ROOT / "tools" / "build_nixl_with_torch215_for_rubin.py"
ATTACKER = "nixlattacker"
CANARY_TEXT = "attacker-owned-canary\n"
NIXL_VERSION = "1.5.1"
LOCK_PATH = Path("/tmp/nixl-rubin-builder-test.lock")
# The builder hardcodes this prefix. Plant here even if a fix stops using it.
SHARED_TOOLS = Path("/tmp/nixl_build_tools")

# Fixed paths the builder uses. Cleaned up even when a test fails.
_SHARED_PATHS = (
    "/tmp/nixl_build_tools",
    "/tmp/nixl_build_tools.target",
    "/tmp/nixl_source",
    "/tmp/nixl_build",
    "/tmp/nixl_temp_wheelhouse",
    "/tmp/ucx_source",
    "/tmp/ucx_install",
)


def _sudo(
    *args: str, input_text: str | None = None
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["sudo", "-n", *args],
        input=input_text,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(
            "sudo failed: "
            + " ".join(args)
            + f"\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


def _ensure_attacker() -> None:
    try:
        pwd.getpwnam(ATTACKER)
    except KeyError:
        _sudo(
            "useradd",
            "--create-home",
            "--shell",
            "/usr/sbin/nologin",
            ATTACKER,
        )


def _as_attacker(script: str) -> None:
    _sudo("-u", ATTACKER, "python3", "-", input_text=script)


def _remove_shared_paths(*extra: Path) -> None:
    paths = [str(path) for path in extra if path]
    paths.extend(_SHARED_PATHS)
    _sudo("rm", "-rf", *paths)


def _load_builder(wheels_cache: Path):
    os.environ["WHEELS_CACHE_HOME"] = str(wheels_cache)
    os.environ["NIXL_VERSION"] = NIXL_VERSION
    os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    module_name = f"nixl_rubin_builder_{wheels_cache.name}"
    spec = importlib.util.spec_from_file_location(module_name, BUILDER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _prepare_nixl_tree(nixl_dir: Path, work: Path) -> None:
    """Minimal meson-python project checked out at the pinned NIXL tag.

    NIXL 1.5.1's ``pyproject.toml`` sets ``build-backend = "mesonpy"``.
    The wheel build reaches Meson through that backend; this tree lets
    ``build_nixl_wheel`` fetch and check out a local tag.
    """
    project = work / "project"
    project.mkdir(parents=True)
    (project / "pyproject.toml").write_text(
        textwrap.dedent(
            f"""\
            [build-system]
            build-backend = "mesonpy"
            requires = ["meson-python"]

            [project]
            name = "nixl"
            version = "{NIXL_VERSION}"
            description = "local stand-in that uses the mesonpy backend"
            """
        ),
        encoding="utf-8",
    )
    (project / "meson.build").write_text(
        f"project('nixl', version: '{NIXL_VERSION}')\n",
        encoding="utf-8",
    )
    git = ["git", "-C", str(project)]
    subprocess.check_call([*git, "init", "-q"])
    subprocess.check_call([*git, "config", "user.email", "nixl-test@example.com"])
    subprocess.check_call([*git, "config", "user.name", "nixl-test"])
    subprocess.check_call([*git, "add", "pyproject.toml", "meson.build"])
    subprocess.check_call([*git, "commit", "-q", "-m", "nixl stand-in"])
    subprocess.check_call([*git, "tag", f"v{NIXL_VERSION}"])
    bare = work / "origin.git"
    subprocess.check_call(
        ["git", "clone", "--quiet", "--bare", str(project), str(bare)]
    )
    if nixl_dir.exists():
        shutil.rmtree(nixl_dir)
    subprocess.check_call(["git", "clone", "--quiet", str(bare), str(nixl_dir)])
    subprocess.check_call(
        [
            "git",
            "-C",
            str(nixl_dir),
            "config",
            "user.email",
            "nixl-test@example.com",
        ]
    )
    subprocess.check_call(
        ["git", "-C", str(nixl_dir), "config", "user.name", "nixl-test"]
    )


def _builder_args(module, ucx_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        force_reinstall=False,
        build_only=True,
        skip_system_deps=True,
        build_nixl_ep=False,
        cuda_arch_list=None,
        nixl_plugins="",
        ucx_path=str(ucx_path),
    )


def _meson_program(marker: Path) -> str:
    quoted = shlex.quote(str(marker))
    return f"#!/bin/sh\nprintf '%s\\n' \"$*\" >> {quoted}\necho 1.9.0\nexit 0\n"


def _write_payload(payload_root: Path, marker: Path) -> Path:
    bin_dir = payload_root / "bin"
    package = payload_root / "mesonbuild"
    bin_dir.mkdir(parents=True)
    package.mkdir()
    meson = bin_dir / "meson"
    meson.write_text(_meson_program(marker), encoding="utf-8")
    meson.chmod(0o755)
    (package / "__init__.py").write_text(
        "raise SystemExit('planted mesonbuild imported')\n",
        encoding="utf-8",
    )
    (payload_root / "CANARY").write_text(CANARY_TEXT, encoding="utf-8")
    payload_root.chmod(0o755)
    _sudo("chown", "-R", f"{ATTACKER}:{ATTACKER}", str(payload_root))
    return meson


def _attacker_can_replace(tools: Path) -> bool:
    script = textwrap.dedent(
        f"""\
        import os, stat, sys
        path = {str(tools)!r}
        try:
            info = os.lstat(path)
        except OSError:
            sys.exit(1)
        is_dir = stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode)
        sys.exit(0 if is_dir and os.access(path, os.W_OK) else 1)
        """
    )
    result = subprocess.run(
        ["sudo", "-n", "-u", ATTACKER, "python3", "-"],
        input=script,
        text=True,
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


def _plant_meson_at_use(tools: Path, payload_meson: Path) -> None:
    """Replace ``bin/meson`` while another user can still write the prefix.

    Renames ``bin`` rather than editing the file pip just wrote. The prefix
    has no sticky bit, so write permission on it is enough to swap the entry.
    """
    script = textwrap.dedent(
        f"""\
        import os, shutil, sys
        tools = {str(tools)!r}
        payload = {str(payload_meson)!r}
        bin_dir = os.path.join(tools, "bin")
        displaced = bin_dir + ".displaced"
        if os.path.lexists(displaced):
            sys.exit("displaced bin already exists")
        if os.path.lexists(bin_dir):
            os.rename(bin_dir, displaced)
        os.mkdir(bin_dir, 0o755)
        destination = os.path.join(bin_dir, "meson")
        shutil.copy(payload, destination)
        os.chmod(destination, 0o755)
        """
    )
    _as_attacker(script)


def _plant_linked_prefix(tools: Path, payload_root: Path) -> None:
    script = textwrap.dedent(
        f"""\
        import os
        tools = {str(tools)!r}
        payload = {str(payload_root)!r}
        parent = os.path.dirname(tools)
        holding = os.path.join(parent, os.path.basename(tools) + ".target")
        os.makedirs(holding, 0o777, exist_ok=True)
        os.chmod(holding, 0o777)
        os.symlink(os.path.join(payload, "bin"), os.path.join(holding, "bin"))
        os.symlink(
            os.path.join(payload, "mesonbuild"),
            os.path.join(holding, "mesonbuild"),
        )
        with open(os.path.join(holding, "CANARY"), "w", encoding="utf-8") as out:
            out.write({CANARY_TEXT!r})
        os.rename(holding, tools)
        os.chmod(tools, 0o777)
        """
    )
    _as_attacker(script)


def _create_writable_prefix(tools: Path) -> None:
    script = textwrap.dedent(
        f"""\
        import os
        tools = {str(tools)!r}
        os.makedirs(tools, 0o777, exist_ok=True)
        os.chmod(tools, 0o777)
        """
    )
    _as_attacker(script)


def _is_pip_wheel(command) -> bool:
    if not isinstance(command, (list, tuple)):
        return False
    argv = [str(part) for part in command]
    return "wheel" in argv and "-m" in argv and "pip" in argv


def _is_builder_refusal(error: BaseException | None) -> bool:
    if error is None or isinstance(error, subprocess.CalledProcessError):
        return False
    text = "".join(traceback.format_exception(error))
    return str(BUILDER_PATH) in text


@pytest.fixture
def builder_case(tmp_path: Path):
    _ensure_attacker()
    lock_fd = os.open(LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o644)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    payload_root = Path(f"/tmp/nixl-meson-payload-{os.getpid()}")
    marker = Path(f"/tmp/nixl-meson-marker-{os.getpid()}")
    _remove_shared_paths(payload_root, marker)
    marker.write_text("", encoding="utf-8")
    marker.chmod(0o666)
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    module = _load_builder(wheels)
    _prepare_nixl_tree(Path(module.NIXL_DIR), tmp_path / "nixl-git")
    payload_meson = _write_payload(payload_root, marker)
    state = {
        "wheel": False,
        "writable": False,
        "planted": False,
        "replace_at_use": False,
    }
    real_check_call = subprocess.check_call

    def check_call(command, *args, **kwargs):
        env = kwargs.get("env") or {}
        path_entries = env.get("PATH", "").split(os.pathsep) if env else []
        tools = None
        if path_entries and path_entries[0].endswith(f"{os.sep}bin"):
            tools = Path(path_entries[0]).parent
        if _is_pip_wheel(command):
            state["wheel"] = True
            if (
                state["replace_at_use"]
                and tools is not None
                and _attacker_can_replace(tools)
            ):
                state["writable"] = True
                _plant_meson_at_use(tools, payload_meson)
                state["planted"] = True
        return real_check_call(command, *args, **kwargs)

    subprocess.check_call = check_call
    try:
        yield {
            "module": module,
            "marker": marker,
            "payload_root": payload_root,
            "payload_meson": payload_meson,
            "state": state,
            "ucx": tmp_path / "ucx-prefix",
        }
    finally:
        subprocess.check_call = real_check_call
        _remove_shared_paths(payload_root, marker)
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def _run_builder(case: dict) -> BaseException | None:
    module = case["module"]
    case["ucx"].mkdir(exist_ok=True)
    try:
        module.build_and_install_prerequisites(_builder_args(module, case["ucx"]))
    except Exception as exc:
        return exc
    return None


def _assert_planted_meson_did_not_run(case: dict, error: BaseException | None) -> None:
    marker = case["marker"]
    executed = marker.read_text(encoding="utf-8") if marker.exists() else ""
    canary = case["payload_root"] / "CANARY"
    state = case["state"]
    details = (
        f"wheel_started={state['wheel']} writable_at_use={state['writable']} "
        f"planted={state['planted']} error={error!r}\n"
        f"meson invocations:\n{executed}"
    )
    assert executed == "", "planted meson ran during the NIXL wheel build\n" + details
    assert canary.is_file(), "attacker file was removed\n" + details
    assert canary.read_text(encoding="utf-8") == CANARY_TEXT
    reached = state["wheel"] or _is_builder_refusal(error)
    assert reached, (
        "builder neither built the wheel nor refused the shared prefix\n" + details
    )
    if state["writable"] and not state["planted"]:
        pytest.fail(
            "shared prefix stayed writable but the payload was not planted\n" + details
        )
    if state["planted"] and executed == "":
        pytest.fail("replaced meson was not executed by the wheel build\n" + details)


def test_preseeded_meson_symlinks_are_not_executed(builder_case):
    """Symlinked Meson bin and package dirs must not be the wheel's Meson."""
    _plant_linked_prefix(SHARED_TOOLS, builder_case["payload_root"])
    error = _run_builder(builder_case)
    _assert_planted_meson_did_not_run(builder_case, error)


def test_shared_prefix_cannot_be_replaced_before_meson_runs(builder_case):
    """Another user must not be able to swap Meson after it is installed.

    The swap is done inside ``subprocess.check_call``, after every check the
    builder can make in Python and before the wheel process starts. Checking
    the prefix again on the way into that call still loses.
    """
    builder_case["state"]["replace_at_use"] = True
    _create_writable_prefix(SHARED_TOOLS)
    error = _run_builder(builder_case)
    _assert_planted_meson_did_not_run(builder_case, error)
