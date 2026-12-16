# ruff: noqa: BLE001, S110, ASYNC230, UP017  # 编排层故意兜底异常；小文件阻塞 IO 可接受；保留 Python 3.10 兼容
import asyncio
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from dotenv import load_dotenv
from openai import AsyncOpenAI

import eval_logic
import gemm_checks
import l3
import profiler
import rag
import roofline
from gemm_shape import dimensions, parse_sizes

load_dotenv()

# 惰性构造 AsyncOpenAI：其构造阶段 httpx2 会读取环境代理（含 ALL_PROXY），
# 若代理配置与依赖不符（如 socks5 代理缺 socksio）会在此抛 ImportError，导致
# 模块导入即崩，连无需 API 的路径（SIZES 非法 / 镜像不可用提前退出）也被拖垮。
# 改为首次真正调用 API 时才构造，且只构造一次。
# 模块级 client 同时是测试注入点：test_* 通过 setattr(async_eval, "client", fake) 注入假 client。
client = None


def _get_client() :
    """
    返回缓存的 AsyncOpenAI 客户端；首次调用时才构造。

    缺 DEEPSEEK_API_KEY 时抛出带变量名的 RuntimeError：OpenAI SDK 原生报错只提
    ``api_key``/``OPENAI_API_KEY``，对"本项目该配哪个 key"不够明确，容易误诊。
    """
    global client
    if client is None :
        api_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
        if not api_key :
            raise RuntimeError(
                "缺少 DEEPSEEK_API_KEY：请在项目根目录 .env 或环境变量中配置"
                "（例如 DEEPSEEK_API_KEY=sk-xxx）后重试。"
            )
        client = AsyncOpenAI(
            api_key = api_key,
            **({"max_retries": 0} if PAIRED else {}),
            base_url = "https://api.deepseek.com",
        )
    return client


# 限制同时最多 1 个任务占用 GPU
gpu_sem = asyncio.Semaphore(1)
_api_calls = ContextVar("api_calls", default=0)
PAIRED = os.getenv("PAIRED_EVENTS") == "1"


def _env_int(name: str, default: int) -> int :
    """
    读取正整数环境变量；缺失/非法/<=0 时回退默认值（坏环境变量不应让整批评测崩溃）。
    """
    try :
        v = int(os.getenv(name, str(default)) or default)
    except (TypeError, ValueError) :
        return default
    return v if v > 0 else default


# Docker 沙箱运行超时上限（秒）；2048 尺寸编译+多次运行可能超过 20s，支持环境变量覆盖。
TIMEOUT_SECONDS = _env_int("TIMEOUT_SECONDS", 20)
# ncu 画像超时上限（秒）：ncu 需多次 replay kernel 采集全部指标，比普通运行慢得多
NCU_TIMEOUT_SECONDS = _env_int("NCU_TIMEOUT_SECONDS", 120)
# 内核计时重复次数（论文计时口径 3.1.4：跑 N 次取中位数，抗首轮冷启动/偶发抖动）
TIMING_REPEATS = _env_int("TIMING_REPEATS", 5)
# API 调用超时 / 重试次数（B6：一次 API 抖动不应毁掉整批）
API_TIMEOUT_SECONDS = _env_int("API_TIMEOUT_SECONDS", 60)
API_RETRIES = _env_int("API_RETRIES", 3)

# 沙箱镜像：必须支持 Blackwell (sm_120)，即 CUDA >= 12.8。
# 12.0.x 不支持 RTX 5060 的 compute_120，编译出的内核无法在该 GPU 上运行。
CUDA_IMAGE = "nvidia/cuda:12.8.2-devel-ubuntu22.04"
# 首次拉取镜像的超时上限（秒）；镜像数 GB，需远大于执行超时
PULL_TIMEOUT_SECONDS = _env_int("PULL_TIMEOUT_SECONDS", 900)
# 拉取重试次数；Docker Hub 走 CDN，弱网下可能偶发 connection timed out，
# docker pull 可断点续传，重试只补缺的层
PULL_RETRIES = _env_int("PULL_RETRIES", 3)

# 画像/分类/反馈证据链落盘目录（运行时产物，已在 .gitignore 忽略）
RESULTS_DIR = "results"

# 配置的 API 模型别名；真实服务模型以 response.model 为准，逐轮落盘。
# 可用 MODEL 环境变量覆盖（P0-1：批跑脚本按 run 注入不同模型）。
MODEL_NAME = os.getenv("MODEL", "deepseek-chat") or "deepseek-chat"
PROMPT_VERSION = "gemm_v3_signed_cancel"

# 目标内核名 demangled 正则（模型生成的 matmul 内核常见命名）。
# 多 kernel 代码里用 --kernel-name 过滤，避免误采 init/融合算子等第一个 launch。
MATMUL_KERNEL_REGEX = r"(matmul|matMul|MatMul|Matmul|matrixMul|matrix_mul|sgemm|gemm|GEMM)"

# RAG 策略卡目录（RAG 设计 §1：knowledge/strategies/*.json）。
# 用 rag.DEFAULT_STRATEGY_DIR（基于 __file__ 的绝对路径），避免 cwd 依赖（P0-1）。
STRATEGY_DIR = rag.DEFAULT_STRATEGY_DIR

# R3 自蒸馏候选卡落盘目录（基于 STRATEGY_DIR 派生的绝对路径，避免 cwd 依赖；P2-2）。
# 人工 review 后再合并进 strategies/，避免自动污染知识库。
CANDIDATES_DIR = os.path.join(os.path.dirname(rag.DEFAULT_STRATEGY_DIR), "candidates")


def _knowledge_config() :
    """
    读取 RAG 消融开关（设计 §4）。默认关闭，保持与引入 RAG 前行为一致。

    - KNOWLEDGE_ENABLED=1/0：知识库开/关（消融主开关）
    - KNOWLEDGE_TOPK：每次注入的策略卡条数（默认 3）
    - mode 固定 'cards'：MVP 仅实现策略卡检索；docs/hybrid 为升级路径（设计 §3.1），未实现。
    """
    return {
        "enabled": os.getenv("KNOWLEDGE_ENABLED", "0") in ("1", "true", "True", "yes", "on"),
        "top_k": _env_int("KNOWLEDGE_TOPK", 3),
        "mode": "cards",
    }


def build_prompt(matrix_size, knowledge_block = None) :
    m,n,k = dimensions(matrix_size)
    reqs = (
        f"写 CUDA 行主序 FP32 GEMM：A[{m},{k}] × B[{k},{n}] = C[{m},{n}]。\n"
        "只输出名为 matmul 的 __global__ 内核以及如下主机启动函数的实现：\n"
        "void launch_gemm(const float* A, const float* B, float* C, int M, int N, int K)\n"
        "三个指针均为设备地址，默认流启动一次。使用向上取整网格，检查边缘，不可假定整除或对称。"
        "平台提供 main、多组输入、计时和校验。不要编写 main、I/O、分配或调用外部库。\n"
    )
    if knowledge_block :
        # 知识库检索结果放在靠后位置（RAG 设计 §5.4：靠后 + 显式引用要求）
        reqs += "\n" + knowledge_block + "\n"
    reqs += "不要任何废话，只要代码。"
    return reqs


async def _docker_run(cmd, container_name, timeout = TIMEOUT_SECONDS) :
    """
    在 timeout 秒内运行 docker 命令；超时则强杀容器并返回已捕获的部分输出。

    返回 (returncode, stdout_bytes, stderr_bytes, timed_out)：
    - 正常结束：returncode 为进程退出码，timed_out=False；
    - 超时：returncode=None，stdout/stderr 为超时前已捕获的部分输出，timed_out=True。
    """
    try :
        proc = await asyncio.to_thread(
            subprocess.run, cmd, check = False, capture_output = True, timeout = timeout
        )
        return proc.returncode, proc.stdout, proc.stderr, False
    except subprocess.TimeoutExpired as e :
        # --rm 之外再兜底强杀一次，避免残留容器占用 GPU
        try :
            await asyncio.to_thread(
                subprocess.run,
                ["docker", "rm", "-f", container_name],
                capture_output = True,
                timeout = 10,
            )
        except Exception :
            pass
        return None, (e.stdout or b""), (e.stderr or b""), True


async def _run_host(cmd_list, timeout, *, cwd=None) :
    """
    宿主侧子进程（ncu 等）。返回 (returncode, stdout_bytes, stderr_bytes, timed_out)。
    """
    try :
        proc = await asyncio.to_thread(
            subprocess.run, cmd_list, cwd=cwd, check = False, capture_output = True, timeout = timeout
        )
        return proc.returncode, proc.stdout, proc.stderr, False
    except subprocess.TimeoutExpired as e :
        return None, (e.stdout or b""), (e.stderr or b""), True


def _usage_dict(usage):
    """
    把 OpenAI usage 对象转成可落盘的 dict（缺失/异常返回 None）。
    """
    if usage is None :
        return None
    try :
        return {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        }
    except Exception :
        return None


async def _chat_completion(messages) :
    """
    带超时/退避重试的 API 调用。返回 (response, usage_dict, error)。

    response 为 None 表示 API_RETRIES 次均失败（error 为最后一次异常）。
    """
    last_err = None
    tries = 1 if PAIRED else API_RETRIES
    for attempt in range(1, tries + 1):
        try :
            client_instance = _get_client()
            _api_calls.set(_api_calls.get() + 1)
            options = {"max_tokens": 2048, "temperature": 0.7} if PAIRED else {}
            if PAIRED and MODEL_NAME.lower().startswith("deepseek"):
                options["extra_body"] = {"thinking": {"type": "disabled"}}
            response = await client_instance.chat.completions.create(**options,
                model = MODEL_NAME, messages = messages, timeout = API_TIMEOUT_SECONDS
            )
            return response, _usage_dict(getattr(response, "usage", None)), None
        except Exception as e :
            last_err = e
            print(f"⚠️ API 调用失败（第 {attempt}/{API_RETRIES} 次）：{e}")
            if attempt < tries :
                await asyncio.sleep(2 ** (attempt - 1))  # 1, 2, 4s 退避
    return None, None, last_err


async def ensure_image() :
    """
    评测前确保沙箱镜像已拉取。

    docker run 首次遇到未缓存镜像会边跑边拉（数 GB），耗时远超 TIMEOUT_SECONDS，
    导致每次 attempt 都被 20s 超时误杀。这里显式先拉取，把拉取与执行超时解耦。
    返回 True 表示镜像可用，False 表示拉取失败（应中止评测）。
    """
    try :
        r = await asyncio.to_thread(
            subprocess.run,
            ["docker", "image", "inspect", CUDA_IMAGE],
            check = False,
            capture_output = True,
            timeout = 30,
        )
        if r.returncode == 0:
            print(f"[镜像] {CUDA_IMAGE} 已缓存，跳过拉取。")
            return True
    except Exception :
        pass

    print(f"[镜像] 拉取 {CUDA_IMAGE}（首次较慢，请耐心等待）...")
    for attempt in range(1, PULL_RETRIES + 1) :
        print(f"[镜像] 拉取尝试 {attempt}/{PULL_RETRIES} ...")
        try :
            r = await asyncio.to_thread(
                subprocess.run,
                ["docker", "pull", CUDA_IMAGE],
                check = False,
                capture_output = True,
                timeout = PULL_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired :
            print(f"[镜像] ⚠️ 拉取超时（>{PULL_TIMEOUT_SECONDS}s）。")
            if attempt < PULL_RETRIES :
                continue
            print(f"[镜像] ❌ 多次超时。请手动执行：docker pull {CUDA_IMAGE}")
            return False
        except Exception as e :
            # docker 不存在 / 守护进程未启动等：优雅返回 False，而不是让异常穿透整个评测
            print(f"[镜像] ⚠️ 拉取异常：{e}")
            if attempt < PULL_RETRIES :
                continue
            return False
        if r.returncode == 0 :
            print("[镜像] ✅ 拉取完成。")
            return True
        print(f"[镜像] ⚠️ 拉取失败：{r.stderr.decode(errors = 'replace')[-300:]}")
        if attempt < PULL_RETRIES :
            print("[镜像] 断点续传重试中...")
            continue
    print(f"[镜像] ❌ 拉取 {PULL_RETRIES} 次均失败。请检查网络后手动执行：docker pull {CUDA_IMAGE}")
    return False


_ncu_bin_cache: str | None = None
_ncu_gb206_cache: bool | None = None


def _ncu_supports_gb206(ncu_bin: str) -> bool :
    """
    运行 ``ncu --list-chips`` 判断该二进制是否认识 gb206（Blackwell 关键判据）。
    """
    try :
        chips = subprocess.run([ncu_bin, "--list-chips"], check = False, capture_output = True, timeout = 15, text = True)
    except Exception :
        return False
    return "gb206" in ((chips.stdout or "") + (chips.stderr or "")).lower()


def _resolve_ncu() -> tuple[str, bool] :
    """
    在候选里挑第一个认识 gb206 的 ncu 二进制，返回 (bin, gb206_ok)。

    新版 ncu（2026.x，支持 gb206）常装在 ``~/.local/nsight-compute/*/ncu`` 且不进 PATH，
    系统 PATH 里的 ``/usr/bin/ncu`` 还是 2024.1.1（不认识 gb206）。逐个候选跑
    ``--list-chips``，命中 gb206 才采用；否则退回首选候选（上层会告警并降级 roofline）。
    """
    candidates = profiler.list_ncu_candidates()
    for cand in candidates :
        if _ncu_supports_gb206(cand) :
            return cand, True
    return (candidates[0] if candidates else "ncu"), False


def _detect_ncu_once() -> tuple[str, bool] :
    """
    只探测一次 ncu，get_ncu_bin / ncu_supports_gb206 共享结果。

    否则两个函数各自调用 _resolve_ncu()，会把 --list-chips 子进程跑两遍。
    """
    global _ncu_bin_cache, _ncu_gb206_cache
    if _ncu_bin_cache is None:
        _ncu_bin_cache, _ncu_gb206_cache = _resolve_ncu()
    return _ncu_bin_cache, bool(_ncu_gb206_cache)


def get_ncu_bin() -> str :
    """
    返回本次运行要用的 ncu 二进制路径（懒加载 + 缓存，全进程只探测一次）。
    """
    return _detect_ncu_once()[0]


def ncu_supports_gb206() -> bool:
    """
    本次运行采用的 ncu 是否认识 gb206（与 get_ncu_bin 共享同一次探测）。
    """
    return _detect_ncu_once()[1]


def probe_host_ncu() :
    """
    探测本次运行将采用的 ncu 是否可用且认识 gb206，返回 (ok, message)。
    """
    ncu_bin = get_ncu_bin()
    try :
        r = subprocess.run([ncu_bin, "--version"], check = False, capture_output = True, timeout = 15, text = True)
    except FileNotFoundError :
        return False, f"宿主未安装 ncu（候选路径均不可用：{profiler.list_ncu_candidates()}）"
    except Exception as e :
        return False, f"ncu 探测异常：{e}"
    if r.returncode != 0 :
        return False, f"ncu 无法执行：{(r.stderr or r.stdout).strip()[-120:]}"
    if ncu_supports_gb206() :
        return True, f"ncu 可用且认识 gb206（{ncu_bin}）"
    return False, f"ncu 已安装但不认识 gb206（--list-chips 无 gb206，需升级；当前用 {ncu_bin}）"


def collect_experiment_meta() :
    """
    从环境变量读取实验元数据（周末批跑的消融标签，P0-1）。

    - EXPERIMENT_ID / CONDITION / REPEAT：由 run_experiment.py 以子进程环境注入；
    - MODEL_NAME：本次运行配置的模型别名（由 MODEL 环境变量解析）。
    未设置时返回 None，便于区分「独立运行」与「批跑条件 run」。
    """
    return {
        "EXPERIMENT_ID": os.getenv("EXPERIMENT_ID"),
        "CONDITION": os.getenv("CONDITION"),
        "REPEAT": os.getenv("REPEAT"),
        "MODEL_NAME": MODEL_NAME,
    }


def _git_snapshot() :
    """
    记录代码版本（论文可复现底线，P0-2）：git_commit=HEAD，git_dirty=工作区是否干净。

    任一步失败只记 None；git_dirty 仅在 git status 成功执行时有意义（False=干净）。
    """
    snap = {"git_commit": None, "git_dirty": None}
    try :
        r = subprocess.run(["git", "rev-parse", "HEAD"], check = False, capture_output = True, timeout = 10, text = True)
        if r.returncode == 0 :
            snap["git_commit"] = r.stdout.strip() or None
    except Exception :
        pass
    try :
        r = subprocess.run(["git", "status", "--porcelain"], check = False, capture_output = True, timeout = 10, text = True)
        if r.returncode == 0 : 
            snap["git_dirty"] = bool(r.stdout.strip())
    except Exception :
        pass
    return snap


def collect_env_snapshot():
    """
    收集环境快照（GPU/驱动/ncu/镜像/依赖版本），供论文复现；任一步失败只记 unavailable。
    """
    import platform

    snap = {"python": platform.python_version()}
    try :
        import numpy
        snap["numpy"] = numpy.__version__
    except Exception :
        snap["numpy"] = "unavailable"
    try:
        import openai as _oai
        snap["openai"] = getattr(_oai, "__version__", "unknown")
    except Exception :
        snap["openai"] = "unavailable"

    def _run(args, timeout = 10) :
        try :
            r = subprocess.run(args, check = False, capture_output = True, timeout = timeout, text = True)
            return (r.stdout or r.stderr or "").strip()
        except Exception as e :
            return f"unavailable: {e}"

    snap["gpu"] = _run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
    ) or "unavailable"
    # GPU 温度/功耗/时钟（论文计时口径 3.1.4：记录运行态环境，佐证计时可信度）
    snap["gpu_temp_power"] = _run(
        ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem", "--format=csv,noheader"]
    ) or "unavailable"
    ncu_bin = get_ncu_bin()
    snap["ncu_bin"] = ncu_bin
    ncu_ver = _run([ncu_bin, "--version"])
    # 记录含 "Version" 的完整版本行（如 "Version 2026.4.0.0 …"）；第一行只是版权标题。
    snap["ncu_version"] = _ncu_version_line(ncu_ver)
    snap["cuda_image"] = _run(
        ["docker", "image", "inspect", CUDA_IMAGE, "--format", "{{.Id}}"]
    ) or "unavailable"
    # 实验元数据（P0-1）+ 代码版本（P0-2），供消融对比与论文复现
    snap.update(collect_experiment_meta())
    snap.update(_git_snapshot())
    return snap


def _ncu_version_line(ncu_ver: str) -> str :
    """
    取 ncu --version 里含 'Version' 的那一行（完整版本号）；无则退回首行。
    """
    if not ncu_ver or ncu_ver.startswith("unavailable"):
        return ncu_ver or "unavailable"
    for line in ncu_ver.splitlines() :
        if "Version" in line:
            return line.strip()
    return ncu_ver.splitlines()[0].strip() if ncu_ver.strip() else "unavailable"


async def _profile_kernel(matrix_size, binary, kernel_name = None) :
    """
    在宿主侧（WSL2）用 ncu profile 容器编译出的二进制；失败/无指标返回 None。

    依赖用户已：① Windows 开 GPU 性能计数器 ② WSL 装支持 GB206 的 ncu。
    注意：容器编译出的二进制在宿主运行需宿主有对应 CUDA runtime（libcudart）；
    若缺失，ncu 会加载失败，此处优雅降级（上层回落到 roofline proxy）。
    """
    if os.getenv("HOST_NCU", "1").lower() in {"0", "false", "off", "no"}:
        return None
    cmd_list = shlex.split(profiler.build_ncu_cmd(os.path.basename(binary), kernel_name, ncu_bin = get_ncu_bin()))
    async with gpu_sem :
        try :
            rc, stdout, stderr, timed_out = await _run_host(
                cmd_list, NCU_TIMEOUT_SECONDS, cwd=os.path.dirname(binary) or "."
            )
            if timed_out or rc != 0:
                print(f"[{matrix_size}] ncu 未完成 (rc={rc}, timeout={timed_out})，忽略部分数据")
                return None
        except Exception as e :
            print(f"[{matrix_size}] ⚠️ ncu 画像失败（宿主异常）: {e}")
            return None

    stdout_str = stdout.decode(errors = "replace")
    stderr_str = stderr.decode(errors = "replace")
    metrics = profiler.parse_ncu_csv(stdout_str)
    if not metrics :
        tail = (stderr_str or stdout_str).strip()[-200:]
        print(f"[{matrix_size}] ⚠️ ncu 未抓到硬件指标，跳过画像（降级 roofline proxy）。{tail}")
        return None
    return metrics


def _empty_record(out_bin) :
    return {
        "attempt": None,
        "ok": False,
        "time_sec": None,
        "ncu_time_sec": None,
        "profile_source": None,
        "max_diff": None,
        "cu_filename": None,
        "binary": None,
        "out_bin": out_bin,
        "bottleneck": None,
        "metrics": None,
        "feedback": None,
        "code": None,
        "source_features": None,
        "speedup_vs_prev": None,
        "applied_cards": [],
        "retrieved_card_ids": None,
        "error_feedback": None,
        "compile_errors": [],
        "compile_stdout_tail": None,
        "compile_stderr_tail": None,
        "timed_out": None,
        "returncode": None,
        "model": None,
        "usage": None,
    }


def _read_source_context(code, compile_errors, before = 2, after = 2) :
    """
    读出错行附近的 .cu 源码片段（带行号），供自我纠错把出错行喂回模型。

    从原始代码提取第一条有行号的错误，无行号时返回 None，
    上层兜底只给报错文本。
    """
    target = None
    for e in compile_errors or []:
        if e.get("line") is not None:
            target = e["line"]
            break
    if target is None :
        return None
    src = code.splitlines()
    lo = max(1, target - before)
    hi = min(len(src), target + after)
    out = []
    for n in range(lo, hi + 1) :
        marker = ">>>" if n == target else "   "
        out.append(f"{marker} {n:4d} | {src[n - 1].rstrip()}")
    return "\n".join(out)


def _extract_code(text: str) -> str:
    fence = re.search(r"```(.*?)```", text, re.DOTALL)
    if not fence:
        return text.strip()
    return re.sub(r"^[ \t]*(?:cpp|c\+\+|cuda|cu|c)[ \t]*\r?\n", "",
                  fence.group(1).lstrip("\r\n"), flags=re.IGNORECASE).strip()


def _container(workdir, name, script):
    return [
        "docker", "run", "--rm", "--name", name, "--memory=2g", "--cpus=1.0",
        "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}",
        "-v", f"{workdir}:/app", "-w", "/app", "--gpus", "all", CUDA_IMAGE,
        "bash", "-c", script,
    ]


async def _audit(work, source):
    """Rebuild with exact allocations, keeping instrumented runs out of timing."""
    reports = []
    for tool in l3.TOOLS:
        name = f"l3-{uuid.uuid4().hex[:12]}"
        compile_cmd = (f"nvcc -lineinfo -arch=sm_120 -DGEMM_DIRECT {source} -o audit && "
                       if tool == "memcheck" else "")
        script = (f"export HOME=/tmp; {compile_cmd}compute-sanitizer --tool {tool} "
                  "--error-exitcode 86 --print-limit 5 --log-file /tmp/audit.log ./audit; "
                  "rc=$?; cat /tmp/audit.log >&2; exit $rc")
        async with gpu_sem:
            try:
                rc, _, stderr, timeout = await _docker_run(
                    _container(work,name,script),name,timeout=_env_int("L3_TIMEOUT_SECONDS",120))
                report = l3.classify(tool,rc,stderr.decode(errors="replace"),timeout)
            except OSError as exc:
                report = l3.classify(tool,None,str(exc))
        reports.append(report)
        if report["status"] != "pass":
            break
    return reports


def _docker_command(workdir, name, source, binary):
    """宿主只传 argv。容器内脚本只使用系统生成的文件名。"""
    if PAIRED:
        return _container(workdir,name,f"nvcc -O3 -arch=sm_120 {source} -lcublas -o {binary} && ./{binary}")
    repeats = " && ".join(f"./{binary}" for _ in range(TIMING_REPEATS))
    return _container(workdir,name,f"nvcc -arch=sm_120 {source} -o {binary} && {repeats}")


def _failure_feedback(record, stdout, stderr):
    errors = eval_logic.extract_compile_errors(stderr + "\n" + stdout)
    record.update(compile_errors=errors, compile_stdout_tail=stdout[-300:].strip(),
                  compile_stderr_tail=stderr[-300:].strip())
    if record["timed_out"]:
        kind = "timeout"
    elif record["returncode"] != 0:
        kind = "run_failed"
    else:
        kind = "no_output" if record["max_diff"] is None else "wrong_result"
    return eval_logic.build_error_feedback(
        errors, _read_source_context(record["code"], errors), kind,
        returncode=record["returncode"], max_diff=record["max_diff"],
        out_bin=record["out_bin"], timeout=TIMEOUT_SECONDS,
        stdout_tail=record["compile_stdout_tail"], stderr_tail=record["compile_stderr_tail"],
    )


def uses_private_stream(code):
    """Static protocol gate for common CUDA stream APIs, not a code sandbox."""
    code = code.replace("\\\n", "")
    tokens = r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\''
    stripped = re.sub(tokens, " ", code, flags=re.DOTALL)
    return bool(re.search(r"\b(?:cudaStreamCreate(?:WithFlags|WithPriority)?|cuStreamCreate(?:WithPriority)?|cudaStreamNonBlocking|cudaStreamPerThread)\b", stripped))


async def _run_candidate(size, ref, record):
    """每轮独立工作目录。先验证并保留矩阵快照，再让画像程序重跑二进制。"""
    m,n,k = dimensions(size)
    if PAIRED and uses_private_stream(record["code"]):
        record.update(protocol_error="non_default_stream", error_feedback="配对协议仅允许默认流，请去掉自建流。")
        return None, None
    number = record["attempt"]
    source = f"matrix_mul_{size}_attempt{number}.cu"
    binary = f"test_{size}_attempt{number}"
    record.update(cu_filename=source, binary=binary)
    with tempfile.TemporaryDirectory(prefix="cuda-eval-") as tmp:
        work = Path(tmp)
        gemm_checks.write_inputs(work / "inputs.bin", size)
        driver = Path(__file__).with_name("gemm_driver.cuh").read_text(encoding="utf-8")
        program = (f'#include <cuda_runtime.h>\n#line 1 "{source}"\n' + record["code"]
                   + f'\n#define GEMM_M {m}\n#define GEMM_N {n}\n#define GEMM_K {k}\n'
                   + f'#define GEMM_CASES {len(gemm_checks.CASE_NAMES)}\n'
                   + f'#define GEMM_OUTPUT "{record["out_bin"]}"\n' + driver)
        if PAIRED:
            # Strict audit rebuilds without the benchmark or cuBLAS launches.
            bench = Path(__file__).with_name("paired.cuh").read_text(encoding="utf-8")
            anchor = "if(fwrite(host,1,sc,output)!=sc)return 5;"
            if driver.count(anchor) != 1:
                raise ValueError("unexpected GEMM driver")
            program = "#include <cublas_v2.h>\n" + program.rsplit(driver,1)[0] + driver.replace(
                anchor, anchor + "\n#ifndef GEMM_DIRECT\n" + bench + "\n#endif\n")
        (work / source).write_text(program, encoding="utf-8")
        name = f"{binary}-{uuid.uuid4().hex[:12]}"
        cmd = _docker_command(work, name, source, binary)
        started = time.perf_counter()
        async with gpu_sem:
            try:
                record["gpu_queue_sec"] = time.perf_counter() - started
                rc, stdout, stderr, timeout = await _docker_run(cmd, name)
            except OSError as exc:
                rc, stdout, stderr, timeout = None, b"", str(exc).encode(), False

        record["docker_wall_sec"] = time.perf_counter() - started
        if rc in (None,125,126,127,81,82,83,84) or timeout:
            record["infra_error"] = "execution_timeout" if timeout else "docker_or_benchmark"
        out = stdout.decode(errors="replace")
        err = stderr.decode(errors="replace")
        record.update(returncode=rc, timed_out=timeout)
        guard = l3.guard_status(rc,err)
        record["l3"] = {"guard":guard,"status":"guard_only" if guard=="pass" else guard,"tools":[]}
        if guard in ("boundary_write","input_write"):
            record["error_feedback"] = f"L3 {guard}: {err[-400:]}。检查边界和步长，A/B 必须保持只读。"
            return None,None
        path = work / record["out_bin"]
        if rc == 0 and not timeout and not path.is_symlink() and path.is_file():
            try:
                got, errors, diff = gemm_checks.check(path, size, ref)
                record.update(ok=not any(errors), max_diff=diff, validation_errors=errors)
            except (OSError, ValueError) as exc:
                err += f"\n{exc}"
        if not record["ok"]:
            record["error_feedback"] = _failure_feedback(record, out, err)
            if record.get("validation_errors"):
                record["error_feedback"] += f" 按 legacy/random1/random2/signed/cancel 顺序的超差元素数为 {record['validation_errors']}，检查行列、步长及边界。"
            return None, None

        if os.getenv("L3_SANITIZER","0")=="1":
            started = time.perf_counter()
            reports = await _audit(work,source)
            record["sanitizer_wall_sec"] = time.perf_counter() - started
            last = reports[-1]
            record["l3"].update(status=last["status"], tools=reports)
            if last["status"]!="pass":
                record.update(ok=False,error_feedback=f"L3 {last['tool']} {last['status']}: {last['diagnostic']}")
                return None,None
        record["time_sec"] = eval_logic.parse_time_seconds_median(out)
        if PAIRED:
            path = work / "paired.txt"
            try:
                if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024:
                    raise ValueError("invalid samples")
                samples = [[], []]
                for line in path.read_text().splitlines():
                    tag, count, value = line.split()
                    count = int(count)
                    if not 2 <= count <= 50 or record.setdefault("paired_calls", count) != count:
                        raise ValueError("invalid paired_calls")
                    if tag not in ("0","1") or eval_logic.valid_duration(float(value)) is None:
                        raise ValueError("invalid sample")
                    samples[int(tag)].append(float(value))
                if list(map(len,samples)) != [5,5]:
                    raise ValueError("incomplete samples")
                record["paired_us"] = samples
                record["timing_source"] = "paired_event_v2"
                record["time_sec"] = median(samples[0]) / 1e6
                record["paired_ratio"] = median(samples[1]) / median(samples[0])
            except (OSError, ValueError):
                record["infra_error"] = "unmeasured"
                record["time_sec"] = None
            return got, None
        started = time.perf_counter()
        try:
            if (work / binary).is_symlink():
                raise ValueError("二进制为符号链接")
            profile = await _profile_kernel(size, str(work / binary), MATMUL_KERNEL_REGEX)
        except Exception as exc:
            print(f"[{size}] 画像异常，降级 roofline proxy：{exc}")
            profile = None
        record["profile_wall_sec"] = time.perf_counter() - started
        return got, profile


def _classify_profile(size, record, profile):
    if isinstance(profile, dict) and profile:
        try:
            label, feedback = profiler.classify_bottleneck(profile)
            ns = eval_logic.valid_duration(profile.get("gpu__time_duration.sum"))
            return "ncu", label, feedback, profile, ns / 1e9 if ns else None
        except Exception as exc:
            print(f"[{size}] 画像分析失败：{exc}")
    try:
        label, feedback, metrics = roofline.roofline_classify(size, record["time_sec"], record["code"])
    except Exception as exc:
        label, feedback, metrics = "unknown", f"画像失败（{exc}）", {}
    return "roofline_proxy", label, feedback, metrics, None


async def evaluate_matrix(matrix_size, run_id, env_snapshot) :
    eval_logic.validate_id(run_id)
    run_start = time.perf_counter()
    feedback_enabled = os.getenv("FEEDBACK_ENABLED","1") != "0"
    kb = _knowledge_config()
    rag_start = time.perf_counter()
    cards = rag.load_cards(STRATEGY_DIR) if kb["enabled"] else []
    rag_sec = time.perf_counter() - rag_start if kb["enabled"] else 0.0
    knowledge_warning = None
    if kb["enabled"] :
        if not cards :
            knowledge_warning = (
                f"KNOWLEDGE_ENABLED=1 但未加载到任何策略卡（目录 {STRATEGY_DIR}）；"
                "本次运行退化为 no-KB 组"
            )
            print(f"[知识库] ⚠️ {knowledge_warning}")
        else :
            print(f"[知识库] 已加载 {len(cards)} 张策略卡")
    m,n,k = dimensions(matrix_size)
    operator_spec = {
        "operator": "matmul",
        "shape": {"M": m, "N": n, "K": k, "batch": 1},
        "dtype": "float32",
    }
    # 本次 run 检索到的策略卡 id 集合（落盘 results 的 knowledge 字段，供消融回溯）
    retrieved_card_ids = set()

    def retrieve_hits(bottleneck = None, source_features = None, ncu_metrics = None) :
        if not kb["enabled"] :
            return []
        nonlocal rag_sec
        started = time.perf_counter()
        try:
            return rag.retrieve(operator_spec, bottleneck=bottleneck, source_features=source_features,
                                ncu_metrics=ncu_metrics, top_k=kb["top_k"], cards=cards)
        finally:
            rag_sec += time.perf_counter() - started

    # 首轮注入（RAG 设计 §3.3）：尚未画像，仅按算子规格检索该算子族的常用优化手段
    first_hits = retrieve_hits()
    knowledge_block = rag.build_context_block(first_hits) if first_hits else None
    for h in first_hits :
        retrieved_card_ids.add(h["card"]["id"])
    messages = [{"role": "user", "content": build_prompt(matrix_size, knowledge_block)}]
    max_retries = 3

    # 参考结果（float64，见 validate.reference_matmul）
    ref = gemm_checks.prepare(matrix_size)
    out_bin = f"cuda_output_{matrix_size}.bin"

    # 记录每一次 attempt 的内核耗时（秒）；无输出（超时/编译失败）记 None。
    # timings = 自报 Time（对照用）；ncu_timings = ncu 可信计时（论文口径 3.1.3）。
    timings = []
    ncu_timings = []

    # best-so-far：只在「结果正确 且 更快」时更新。即使后续 attempt 把模型改坏，
    # 也不会丢掉前面已找到的正确且更快的内核（P0：成功后继续优化，失败会「反杀」成功）。
    best = {
        "ok": False,
        "attempt": None,
        "cu_filename": None,
        "binary": None,
        "effective_time": None,   # 比较「更快」用的耗时（优先 ncu 可信计时，其次自报）
        "self_reported_time": None,
        "ncu_time_sec": None,
        "max_diff": None,
        "bottleneck": None,
        "profile_source": None,
        "metrics": None,
        "feedback": None,
    }
    # 每轮结构化记录，落盘用于回溯「瓶颈 → 策略 → 收益」证据链
    records = []

    # R3 归因/自蒸馏的跨轮状态：追踪「上一成功轮」的源码特征/检索卡/有效耗时，
    # 用于推断本轮实际应用了哪张卡（applied_cards）并计算加速比（speedup_vs_prev）。
    prev_feats = None            # 上一成功轮的源码特征（roofline.source_features 输出）
    prev_retrieved = []          # 上一轮检索并注入的卡 id（本轮尝试应用的对象）
    prev_clock = first_clock = None
    prev_time = None             # 上一成功轮的有效耗时（秒）
    first_ok_time = None         # 第一次成功 attempt 的有效耗时（蒸馏 speedup 基准）
    best_source_features = None  # 当前 best 内核的源码特征（蒸馏候选卡指纹）
    best_applied_cards = []      # 当前 best attempt 实际应用的卡（P1-1：非空则只追加证据，不蒸馏新卡）
    confidence_events = {}       # card_id -> {delta, current_confidence, rounds[], evidence[]}

    cards_by_id = {c.get("id"): c for c in cards}

    def accumulate_confidence(cids, improved, attempt, applied, speedup = None) :
        """
        把一轮的置信度增量累加到 confidence_events（失败轮 improved=False 惩罚上轮注入卡）。

        提速且真正应用时（improved 且 applied）追加 evidence（run_id/matrix_size/speedup），
        供 R3c 合并 CLI 写回卡片 evidence（P1-4）。"""
        for cid in cids :
            card = cards_by_id.get(cid)
            current = float(card.get("confidence", 0.5)) if card else 0.5
            delta = rag.compute_confidence_updates([cid], improved).get(cid, 0.0)
            ev = confidence_events.setdefault(cid, {
                "delta": 0.0, "current_confidence": current, "rounds": [],
            })
            ev["delta"] = round(ev["delta"] + delta, 6)
            ev["rounds"].append({"attempt": attempt, "applied": bool(applied), "improved": bool(improved)})
            if improved and applied and speedup is not None :
                ev.setdefault("evidence", []).append({
                    "run_id": run_id,
                    "matrix_size": matrix_size,
                    "attempt": attempt,
                    "speedup": round(float(speedup), 4),
                })

    for attempt in range(max_retries) :
        print(f"\n[{matrix_size}] ==========================================")
        print(f"[{matrix_size}] 🚀 开始第 {attempt + 1} 次生成与评测...")

        _api_calls.set(0)
        api_start = time.perf_counter()
        response, usage, api_err = await _chat_completion(messages if feedback_enabled else messages[:1])
        api_wall = time.perf_counter() - api_start
        choices = getattr(response, "choices", None)
        message = getattr(choices[0], "message", None) if isinstance(choices, (list, tuple)) and choices else None
        raw_text = getattr(message, "content", None)
        pure_code = _extract_code(raw_text) if isinstance(raw_text, str) else ""
        record = _empty_record(out_bin)
        record.update(attempt=attempt + 1, model=getattr(response, "model", None), usage=usage)
        record.update(api_wall_sec=api_wall, api_calls=_api_calls.get())
        if response is None:
            record["infra_error"] = "api"
        record["elapsed_sec"] = time.perf_counter() - run_start
        records.append(record)
        timings.append(None)
        ncu_timings.append(None)
        if not pure_code:
            record["error_feedback"] = (f"API 调用失败（{api_err}）" if response is None
                                        else "API 返回空内容或无效代码")
            print(f"[{matrix_size}] {record['error_feedback']}")
            continue

        record["code"] = pure_code
        eval_start = time.perf_counter()
        got, profile = await _run_candidate(matrix_size, ref, record)
        record["eval_wall_sec"] = time.perf_counter() - eval_start
        record["elapsed_sec"] = time.perf_counter() - run_start
        if not record["ok"]:
            if record.get("l3",{}).get("status") in ("unavailable","timeout","inconclusive") and record["l3"]["tools"]:
                print(f"[{matrix_size}] L3 检查未完成，停止本尺寸，保留已验证结果。")
                break
            if not feedback_enabled:
                continue
            messages.extend([{"role": "assistant", "content": raw_text},
                             {"role": "user", "content": record["error_feedback"]}])
            if prev_retrieved:
                accumulate_confidence(prev_retrieved, False, attempt + 1, applied=False)
            continue

        time_sec = timings[-1] = record["time_sec"]
        source, label, feedback, metrics, ncu_time_sec = _classify_profile(matrix_size, record, profile)
        if label not in (None, "unknown"):
            print(f"[{matrix_size}] 🧭 瓶颈分类: {label}（{source}）")

        record["ncu_time_sec"] = ncu_time_sec
        ncu_timings[-1] = ncu_time_sec
        record["profile_source"] = source
        record["bottleneck"] = label
        record["metrics"] = metrics
        record["feedback"] = feedback

        # R3 归因/蒸馏：源码特征 + 加速比，每轮成功都记录（无论瓶颈标签为何）
        feats = roofline.source_features(pure_code)
        record["source_features"] = feats
        effective_time = ncu_time_sec if ncu_time_sec is not None else time_sec
        clock = "ncu" if ncu_time_sec is not None else "self"
        if prev_clock == clock:
            record["speedup_vs_prev"] = eval_logic.compute_speedup(prev_time, effective_time)

        # 归因：由上一轮检索卡 + 前后两轮源码特征变化推断本轮实际应用了哪张卡
        applied_cards = []
        if prev_feats is not None and prev_retrieved :
            applied_cards = rag.infer_applied_cards(prev_retrieved, prev_feats, feats, cards)
        record["applied_cards"] = applied_cards

        # 置信度增量：应用卡按本轮是否更快给 +/-0.05（speedup>1 视为 improved）。
        # speedup 无法计算（上一轮无计时）时不做任何置信度更新，避免把「无法比较」
        # 误判成「变慢」而扣分。
        improved = record["speedup_vs_prev"] is not None and record["speedup_vs_prev"] > 1.0
        if applied_cards and record["speedup_vs_prev"] is not None :
            accumulate_confidence(applied_cards, improved, attempt + 1, applied = True,
                                  speedup = record["speedup_vs_prev"])

        # 画像后检索（RAG 设计 §3.3）：按瓶颈指纹 + 源码特征检索策略卡，
        # 供下一轮反馈注入；结果记入 record 的 retrieved_card_ids 证据链
        fb_hits = []
        knowledge_feedback = None
        if label in ("memory", "compute", "latency") :
            ncu_metrics = metrics if source == "ncu" else None
            fb_hits = retrieve_hits(bottleneck = label, source_features = feats, ncu_metrics = ncu_metrics)
            for h in fb_hits :
                retrieved_card_ids.add(h["card"]["id"])
            knowledge_feedback = rag.build_context_block(fb_hits) if fb_hits else None
        record["retrieved_card_ids"] = [h["card"]["id"] for h in fb_hits]

        # best-so-far 更新：仅当「正确且更快」才更新（更快优先用 ncu 可信计时）
        if first_ok_time is None :
            first_ok_time, first_clock = effective_time, clock
        prefer = eval_logic.prefer_measurement(best, ncu_time_sec, time_sec)
        if PAIRED:
            prefer = not best["ok"] or record.get("paired_ratio",0) > best.get("paired_ratio",0)
        if prefer:
            if PAIRED:
                best["paired_ratio"] = record.get("paired_ratio",0)
                best["timing_source"] = record.get("timing_source")
            best.update({
                "ok": True,
                "attempt": attempt + 1,
                "cu_filename": record["cu_filename"],
                "binary": record["binary"],
                "effective_time": effective_time,
                "self_reported_time": time_sec,
                "ncu_time_sec": ncu_time_sec,
                "max_diff": record["max_diff"],
                "bottleneck": label,
                "profile_source": source,
                "metrics": metrics,
                "feedback": feedback,
            })
            best_source_features = feats
            best_applied_cards = applied_cards
            run_dir = Path(RESULTS_DIR) / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            got.tofile(run_dir / f"{matrix_size}_best.bin")
            if best["effective_time"] is not None :
                print(f"[{matrix_size}] ✅ 更新最优：attempt {attempt + 1}，耗时 {best['effective_time']:.6f}s")
            else :
                print(f"[{matrix_size}] ✅ 记录首个正确结果：attempt {attempt + 1}")

        prev_clock = clock
        # 更新下一轮归因所用的「上一成功轮」状态
        prev_feats = feats
        prev_retrieved = [h["card"]["id"] for h in fb_hits]
        prev_time = effective_time

        # 瓶颈识别 → 策略选择 → 自动迭代：memory/compute/latency 三类瓶颈都要接策略继续优化
        if not feedback_enabled:
            continue
        if (PAIRED or label in ("memory", "compute", "latency")) and attempt + 1 < max_retries :
            feedback = feedback or "请继续优化，保持接口及正确性。"
            if PAIRED and "paired_ratio" in record:
                feedback = f"本次配对吞吐为 cuBLAS 的 {record['paired_ratio']:.2%}。"+feedback
            feedback_msg = feedback
            if knowledge_feedback :
                feedback_msg = feedback + "\n\n" + knowledge_feedback
            messages.append({"role": "assistant", "content": raw_text})
            messages.append({"role": "user", "content": feedback_msg})
            print(f"[{matrix_size}] 🔄 检测到 {label} 瓶颈，检索到 {len(fb_hits)} 张策略卡，已反馈给 AI 继续优化...")
            continue

        # 无瓶颈（unknown / 画像缺失）→ 没有有效策略可反馈，停止迭代
        break

    # 循环结束：只要有 best 就返回成功；后续 attempt 失败不会「反杀」已找到的最优
    timestamp = datetime.now(timezone.utc).isoformat()

    # R3 自蒸馏 + 置信度更新（仅知识库开启时；产物供人工 review 后合并）
    candidates_created = []
    knowledge_updates_applied = {}
    if kb["enabled"] :
        # 蒸馏判断：best 比第一次成功 attempt 更快（speedup>1）才可能产出新知识。
        best_clock = "ncu" if best["ncu_time_sec"] is not None else "self"
        speedup = (eval_logic.compute_speedup(first_ok_time, best["effective_time"])
                   if best["ok"] and first_clock == best_clock else None)
        distill_candidate = None
        if speedup is not None and speedup > 1.0 :
            if best_applied_cards :
                # P1-1：提速来自应用**知识库里已有的卡** → 只追加 evidence（已随
                # confidence_events 记录），不再蒸馏重复候选卡，避免候选库堆满已知策略副本。
                print(
                    f"[{matrix_size}] 🧪 提速来自已应用策略卡 {best_applied_cards}，"
                    "跳过新候选卡蒸馏（证据已入 knowledge_updates）"
                )
            else :
                distill_candidate = rag.distill_from_run({
                    "ok": True,
                    "bottleneck": best.get("bottleneck"),
                    "source_features": best_source_features or {},
                    "speedup": speedup,
                    "run_id": run_id,
                    "matrix_size": matrix_size,
                    "attempt": best.get("attempt"),
                    "operator_spec": operator_spec,
                })

        # 置信度增量 → knowledge_updates_applied（纯逻辑，供 payload 与合并 CLI 使用）
        for cid, ev in confidence_events.items() :
            cur = ev["current_confidence"]
            knowledge_updates_applied[cid] = {
                "delta": ev["delta"],
                "current_confidence": cur,
                "suggested_confidence": rag.clamp_confidence(cur + ev["delta"]),
                "rounds": ev["rounds"],
                "evidence": ev.get("evidence", []),
            }

        # 落盘（P1-3：整块 I/O 包 try/except，失败只告警，绝不阻断 persist_result）
        try :
            if distill_candidate :
                os.makedirs(CANDIDATES_DIR, exist_ok = True)
                # P1-2：文件名与候选卡 id 一致（id 已含 {N}-a{attempt}），避免跨尺寸互覆盖
                cand_path = os.path.join(CANDIDATES_DIR, f"{distill_candidate['id']}.json")
                with open(cand_path, "w", encoding = "utf-8") as f :
                    json.dump(distill_candidate, f, ensure_ascii = False, indent = 2, default = str)
                candidates_created.append(distill_candidate["id"])
                print(f"[{matrix_size}] 🧪 蒸馏候选卡 {distill_candidate['id']} → {cand_path}")

            if confidence_events :
                run_dir = os.path.join(RESULTS_DIR, str(run_id))
                os.makedirs(run_dir, exist_ok = True)
                # P0-1：文件名带尺寸，避免并发尺寸间互相覆盖同一 knowledge_updates.json
                updates_path = os.path.join(run_dir, f"knowledge_updates_{matrix_size}.json")
                with open(updates_path, "w", encoding = "utf-8") as f :
                    json.dump({
                        "run_id": run_id,
                        "matrix_size": matrix_size,
                        "updates": knowledge_updates_applied,
                    }, f, ensure_ascii = False, indent = 2, default = str)
                print(f"[{matrix_size}] 📝 置信度更新已落盘：{updates_path}")
        except Exception as e :
            print(f"[{matrix_size}] ⚠️ R3 蒸馏/更新落盘失败（不影响评测结果）：{e}")

    knowledge = {
        "enabled": kb["enabled"],
        "mode": kb["mode"],
        "top_k": kb["top_k"],
        "cards_loaded": len(cards),
        "retrieved_card_ids": sorted(retrieved_card_ids),
        "candidates_created": candidates_created,
        "knowledge_updates_applied": knowledge_updates_applied,
    }
    if knowledge_warning :
        knowledge["warning"] = knowledge_warning
    payload = eval_logic.build_result_payload(
        run_id = run_id,
        timestamp = timestamp,
        matrix_size = matrix_size,
        model_name = MODEL_NAME,
        prompt_version = PROMPT_VERSION,
        best = best,
        records = records,
        env_snapshot = env_snapshot,
        knowledge = knowledge,
    )
    payload["l3_policy"] = "strict" if os.getenv("L3_SANITIZER","0")=="1" else "guards"
    payload.update(feedback_enabled=feedback_enabled, max_attempts=max_retries,
                   wall_time_sec=time.perf_counter()-run_start,
                   metric_protocol="paired_event_v2" if PAIRED else None)
    if PAIRED:
        payload["generation_budget"] = {"K": max_retries, "max_output_per_call": 2048,
                                        "temperature": 0.7, "retries": 0,
                                        "thinking": "disabled" if MODEL_NAME.lower().startswith("deepseek") else "default",
                                        "docker_timeout_sec": TIMEOUT_SECONDS,
                                        "api_timeout_sec": API_TIMEOUT_SECONDS,
                                        "parent_timeout_sec": os.getenv("ABC_PARENT_TIMEOUT"),
                                        "max_total_tokens": None, "max_api_cost": None, "max_wall_sec": None}
        interrupted = any((a.get("l3") or {}).get("tools") and
                          a["l3"]["status"] in ("unavailable","timeout","inconclusive") for a in records)
        payload.update(attempts_used=len(records),budget_exhausted=False,rag_wall_sec=rag_sec,
                       stop_reason="audit_interrupted" if interrupted else "attempt_limit")
    payload["shape"] = operator_spec["shape"]
    payload["validation"] = {"cases": list(gemm_checks.CASE_NAMES), "seed": gemm_checks.SEED}
    path, index_path = eval_logic.persist_result(payload, RESULTS_DIR)
    print(f"[{matrix_size}] 证据链已落盘：{path}（索引 {index_path}）")

    if best["ok"] :
        if best["effective_time"] is not None :
            print(f"[{matrix_size}] ✅ 完成：最优 attempt {best['attempt']}，耗时 {best['effective_time']:.6f}s")
        else :
            print(f"[{matrix_size}] ✅ 完成：最优 attempt {best['attempt']}")
        return True, timings, ncu_timings
    print(f"[{matrix_size}] 🚨 达到最大重试次数，失败。")
    return False, timings, ncu_timings


async def main() :
    # 尺寸由 SIZES 环境变量控制（逗号分隔，缺省 256,512,1024）。
    # P1：run_experiment 注入 SIZES，保证 smoke/分段实验只跑指定尺寸，不再写死三尺寸。
    try :
        sizes = parse_sizes(os.getenv("SIZES", "256,512,1024"))
    except ValueError as exc:
        print(f"[启动] SIZES 参数错误：{exc}")
        return 1

    print("================ 开始并发评测 ================")
    if not await ensure_image() :
        print("================ 沙箱镜像不可用，评测中止 ================")
        return 1

    _, ncu_msg = probe_host_ncu()
    print(f"[ncu] 宿主探测：{ncu_msg}")

    # run_id 可由 RUN_ID 环境变量覆盖（P0-3：批跑脚本按 run 注入确定性 id，便于归档）
    run_id = os.getenv("RUN_ID") or (
        datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    )
    try:
        eval_logic.validate_id(run_id)
        (Path(RESULTS_DIR) / run_id).mkdir(parents=True, exist_ok=False)
    except (ValueError, OSError) as exc:
        print(f"[启动] {exc}")
        return 1
    env_snapshot = collect_env_snapshot()
    print(f"[run] run_id={run_id}")

    # 一个尺寸抛出异常时，其他尺寸仍可完成并保存记录。
    tasks = [evaluate_matrix(size, run_id, env_snapshot) for size in sizes]
    results = await asyncio.gather(*tasks, return_exceptions = True)
    for size, res in zip(sizes, results) :
        if isinstance(res, Exception) :
            print(f"[汇总] 尺寸 {size}: ❌异常 {res!r}")
        else :
            ok, _timings, _ncu_timings = res
            print(f"[汇总] 尺寸 {size}: {'✅成功' if ok else '❌失败'}")

    # 打印每个尺寸各次 attempt 的内核耗时列表（单位：秒），供画性能演进图。
    # 论文口径 3.1.3：以 ncu 可信计时（kernel-only）为准，自报 Time 作对照。
    def fmt(t) :
        return "None" if t is None else f"{t:.6f}"

    print("\n========== 性能演进：ncu 可信计时（每次 attempt，秒） ==========")
    for size, res in zip(sizes, results) :
        if isinstance(res, Exception):
            print(f"[{size}] [异常]")
            continue
        _ok, _timings, ncu_timings = res
        print(f"[{size}] [{', '.join(fmt(t) for t in ncu_timings)}]")
    print("\n========== 对照：自报 Time（每次 attempt，秒） ==========")
    for size, res in zip(sizes, results) :
        if isinstance(res, Exception) :
            print(f"[{size}] [异常]")
            continue
        _ok, timings, _ncu_timings = res
        print(f"[{size}] [{', '.join(fmt(t) for t in timings)}]")
    print("==============================================================")
    print("================ 评测全部结束 ================")

    # 区分执行异常与正常评测失败，避免批跑器重抽负样本。
    if any(isinstance(res, Exception) for res in results):
        return 2
    all_ok = True
    for res in results :
        if isinstance(res, Exception) or not (res and res[0]) :
            all_ok = False
            break
    return 0 if all_ok else 1


if __name__ == "__main__" :
    sys.exit(asyncio.run(main()) or 0)
