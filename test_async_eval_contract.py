"""async_eval.py 的契约与健壮性测试（v2.1 增强）。"""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
from unittest import mock

import numpy as np

import async_eval
import validate

REPO = os.path.dirname(os.path.abspath(async_eval.__file__))


class _FakeResponse:
    def __init__(self, content):
        message = type("Msg", (), {"content": content})()
        self.choices = [type("Choice", (), {"message": message})()]
        self.model = "fake"
        self.usage = None


class _FakeCompletions:
    def __init__(self, responses):
        self._responses = list(responses)

    async def create(self, **kwargs):
        return self._responses.pop(0)


def _fake_client(responses):
    chat = type("Chat", (), {"completions": _FakeCompletions(responses)})()
    return type("Client", (), {"chat": chat})()


def _fake_docker_run(n, times):
    counter = {"n": 0}

    async def fake(cmd, container_name, timeout=None):
        counter["n"] += 1
        ref = validate.reference_matmul(n)
        workdir = cmd[cmd.index("-v") + 1].removesuffix(":/app")
        ref.astype(np.float32).tofile(os.path.join(workdir, f"cuda_output_{n}.bin"))
        return 0, f"Time: {times[counter['n'] - 1]} seconds\n".encode(), b"", False

    return fake


async def _raising_profile(matrix_size, binary, kernel_name=None):
    raise RuntimeError("ncu exploded")


def test_timeout_constants_are_env_configurable():
    script = (
        "import json, async_eval\n"
        "print(json.dumps([async_eval.TIMEOUT_SECONDS, async_eval.NCU_TIMEOUT_SECONDS,"
        " async_eval.PULL_TIMEOUT_SECONDS, async_eval.API_RETRIES]))\n"
    )
    env = os.environ.copy()
    env.update({"TIMEOUT_SECONDS": "41", "NCU_TIMEOUT_SECONDS": "241",
                "PULL_TIMEOUT_SECONDS": "999", "API_RETRIES": "4",
                "PYTHONPATH": REPO})
    out = subprocess.run([sys.executable, "-c", script], cwd=REPO, env=env,
                         check=False, capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr[-500:]
    values = json.loads(out.stdout.strip().splitlines()[-1])
    assert values == [41, 241, 999, 4], values


def test_sizes_deduplicated_in_main():
    sizes_seen = []

    async def fake_ensure_image():
        return True

    async def fake_evaluate(size, run_id, env_snapshot):
        sizes_seen.append(size)
        return True, [1.0], [0.5]

    saved = {name: getattr(async_eval, name) for name in
             ("ensure_image", "probe_host_ncu", "collect_env_snapshot", "evaluate_matrix")}
    async_eval.ensure_image = fake_ensure_image
    async_eval.probe_host_ncu = lambda: (True, "stub")
    async_eval.collect_env_snapshot = dict
    async_eval.evaluate_matrix = fake_evaluate
    try:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(async_eval, "RESULTS_DIR", tmp), \
                mock.patch.dict(os.environ,
                             {"SIZES": "512,512,1024, 512", "RUN_ID": "run-contract"},
                             clear=False):
            rc = asyncio.run(async_eval.main())
    finally:
        for name, value in saved.items():
            setattr(async_eval, name, value)
    assert rc == 0
    assert sizes_seen == [512, 1024], sizes_seen


def test_missing_api_key_has_clear_error():
    old_client = async_eval.client
    async_eval.client = None
    try:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DEEPSEEK_API_KEY", None)
            try:
                async_eval._get_client()
            except RuntimeError as exc:
                assert "DEEPSEEK_API_KEY" in str(exc)
            else:
                raise AssertionError("缺少 key 时应抛 RuntimeError")
    finally:
        async_eval.client = old_client


def test_evaluate_matrix_survives_profile_exception():
    tmp = tempfile.mkdtemp()
    old_cwd = os.getcwd()
    saved = {name: getattr(async_eval, name) for name in
             ("client", "_docker_run", "_profile_kernel", "RESULTS_DIR",
              "_knowledge_config")}
    try:
        os.chdir(tmp)
        async_eval.client = _fake_client([_FakeResponse("// code")] * 3)
        async_eval._docker_run = _fake_docker_run(16, [0.5, 0.5, 0.5])
        async_eval._profile_kernel = _raising_profile
        async_eval.RESULTS_DIR = os.path.join(tmp, "results")
        async_eval._knowledge_config = lambda: {"enabled": False, "top_k": 3,
                                                "mode": "cards"}
        ok, timings, _ = asyncio.run(
            async_eval.evaluate_matrix(16, "run-profile-crash", {}))
        assert ok is True
        assert timings and timings[0] is not None
        with open(os.path.join(tmp, "results", "run-profile-crash", "16.json"),
                  encoding="utf-8") as f:
            payload = json.load(f)
        assert payload["attempts"][0]["ok"] is True
    finally:
        for name, value in saved.items():
            setattr(async_eval, name, value)
        os.chdir(old_cwd)
        shutil.rmtree(tmp, ignore_errors=True)


def test_main_invalid_sizes_returns_one():
    for value in ("bad", "0,-1", "16,-1", ""):
        with mock.patch.dict(os.environ, {"SIZES": value}, clear=False):
            assert asyncio.run(async_eval.main()) == 1, value


def test_build_prompt_contract():
    prompt = async_eval.build_prompt(256)
    assert "256*256" in prompt
    assert "A[i][j] = ((i+j)%10)*0.1f" in prompt
    assert "Time: xxx seconds" in prompt
    assert "cuda_output_256.bin" in prompt
    assert "fwrite(C, sizeof(float), 256*256, fp)" in prompt
    with_kb = async_eval.build_prompt(256, "[知识库检索结果] X")
    assert with_kb.index("[知识库检索结果] X") > with_kb.index("cuda_output_256.bin")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)} tests passed.")
