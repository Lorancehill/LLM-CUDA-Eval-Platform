#!/usr/bin/env python3
"""一键跑批脚本（P0-3）：参数化地以独立子进程批量运行 async_eval.py。

用法：
    python run_experiment.py --exp exp1 --sizes 256,512,1024 --kb 0,1 --repeats 3
    python run_experiment.py --exp exp1 --sizes 512 --kb 1 --repeats 1 --model deepseek-flash
    python run_experiment.py --exp exp1 --kb 0,1 --repeats 3 --dry-run

每个 run = 一个独立子进程跑 async_eval.py（干净状态），通过环境变量注入实验元数据：
    EXPERIMENT_ID / CONDITION / REPEAT / RUN_ID / MODEL / KNOWLEDGE_ENABLED / KNOWLEDGE_TOPK
- 子进程 stdout+stderr 落 experiments/{exp_id}/logs/{run_id}.log；
- async_eval 先把结果写进 results/{run_id}/，本脚本再归档（复制）到
  experiments/{exp_id}/runs/{run_id}/；
- 完整的评测失败计入 failed；缺失结果等执行异常隔离后重试一次，仍异常记 skipped；
- 每完成一组更新 experiments/{exp_id}/summary.csv。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import l3
from eval_logic import index_lock, validate_id
from gemm_shape import parse_sizes
from result_io import atomic_text, load_result, timing

HERE = os.path.dirname(os.path.abspath(__file__))
ASYNC_EVAL = os.path.join(HERE, "async_eval.py")
RESULTS_DIR = os.path.join(HERE, "results")

_KB_ON = {"1", "true", "on", "yes"}


def _kb_enabled(kb: str) -> bool:
    value = kb.strip().lower()
    if value not in _KB_ON | {"0", "false", "off", "no"}:
        raise ValueError(f"--kb 未知取值：{kb!r}")
    return value in _KB_ON


def build_cells(args) -> list[dict]:
    """验证并展开试验矩阵，避免重复预算和同名 CSV 列。"""
    experiment = validate_id(getattr(args, "exp", "exp1"))
    sizes = parse_sizes(args.sizes)
    kbs = [x.strip().lower() for x in args.kb.split(",")]
    if len({_kb_enabled(k) for k in kbs}) != len(kbs):
        raise ValueError("--kb 条件重复")
    if (
        args.repeats < 1
        or getattr(args, "run_timeout", 1800) < 1
        or (getattr(args, "topk", None) is not None and args.topk < 1)
    ):
        raise ValueError("--repeats、--run-timeout、--topk 必须是正整数")
    cells = []
    abc = getattr(args, "abc", False)
    if abc and getattr(args, "order_seed", None) is None:
        raise ValueError("--abc requires --order-seed")
    for kb in ("A","B","C") if abc else kbs:
        cond = kb if abc else validate_id(f"{args.cond}{kb}")
        if len(f"{experiment}-{cond}-r{args.repeats}".encode()) > 200:
            raise ValueError("实验或条件名称过长")
        for repeat in range(1, args.repeats + 1):
            cells.append(
                {
                    "kb": str(int(kb=="C")) if abc else kb,
                    **({"feedback": kb!="A"} if abc else {}),
                    "condition": cond,
                    "repeat": repeat,
                    "sizes": sizes,
                    "knowledge_enabled": kb=="C" if abc else _kb_enabled(kb),
                }
            )
    if getattr(args, "order_seed", None) is not None:
        rng = random.Random(args.order_seed)
        blocks = [cells[i :: args.repeats] for i in range(args.repeats)]
        for block in blocks:
            rng.shuffle(block)
        return [cell for block in blocks for cell in block]
    return cells


def _run_id(exp: str, cond: str, repeat: int) -> str:
    """确定性前缀 + 随机后缀，保证重试不撞目录、仍可肉眼归组。"""
    return f"{exp}-{cond}-r{repeat}-{uuid.uuid4().hex[:12]}"


def _child_env(args, cell: dict, run_id: str) -> dict:
    env = os.environ.copy()
    if "feedback" in cell:
        env.update(FEEDBACK_ENABLED=str(int(cell["feedback"])), PAIRED_EVENTS="1", ABC_PARENT_TIMEOUT=str(getattr(args,"run_timeout",1800)))
    env["EXPERIMENT_ID"] = args.exp
    env["CONDITION"] = cell["condition"]
    env["REPEAT"] = str(cell["repeat"])
    env["RUN_ID"] = run_id
    env["SIZES"] = ",".join(str(s) for s in cell["sizes"])
    env["KNOWLEDGE_ENABLED"] = "1" if cell["knowledge_enabled"] else "0"
    if args.topk is not None:
        env["KNOWLEDGE_TOPK"] = str(args.topk)
    if args.model:
        env["MODEL"] = args.model
    # 子进程 stdout 是管道，默认块缓冲会让日志迟迟不落盘；强制行缓冲
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_one(args, cell: dict, run_id: str) -> tuple[int, str]:
    """跑一个子进程，返回 (returncode, 错误尾部)。stdout/stderr 落日志文件。"""
    log_dir = os.path.join(HERE, "experiments", args.exp, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{run_id}.log")
    cmd = [args.python, ASYNC_EVAL]
    err_tail = ""
    with open(log_path, "x", encoding="utf-8") as log:
        try:
            proc = subprocess.run(
                cmd,
                cwd=HERE,
                env=_child_env(args, cell, run_id),
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=args.run_timeout,
                check=False,
            )
            return proc.returncode, ""
        except subprocess.TimeoutExpired:
            err_tail = f"run 超时（>{args.run_timeout}s）"
            log.write(f"\n[run_experiment] {err_tail}\n")
            return 1, err_tail
        except (OSError, ValueError) as e:
            err_tail = f"子进程启动失败：{e}"
            log.write(f"\n[run_experiment] {err_tail}\n")
            return 1, err_tail


def _ids(values):
    return (
        [value for value in values if isinstance(value, str)]
        if isinstance(values, list)
        else []
    )


def _size_metrics(data):
    kb = data["knowledge"]
    attempts = data["attempts"]
    best, source = timing(data["best"], "effective_time")
    first = next((a for a in attempts if a.get("ok") is True), {})
    first_time, first_source = timing(first)
    applied = {cid for a in attempts for cid in _ids(a.get("applied_cards"))}
    return {
        "attempts_used": data.get("attempts_used", len(attempts)),
        "stop_reason": data.get("stop_reason"),
        "success": data["success"],
        "l3_incomplete": any(
            isinstance(a.get("l3"), dict)
            and a["l3"].get("tools")
            and l3.audit_status(a) in ("unavailable", "timeout", "inconclusive")
            for a in attempts
        ),
        "l3_best": l3.audit_summary(attempts, data["best"].get("attempt")),
        "l3_last": l3.audit_status(attempts[-1]) if attempts else "unknown",
        "best_sec": best,
        "first_sec": first_time,
        "first_source": first_source,
        "timing_source": source,
        "cards_loaded": kb.get("cards_loaded"),
        "applied_cards": ";".join(sorted(applied)),
        "candidates": ";".join(_ids(kb.get("candidates_created"))),
    }


def read_run_metrics(run_id: str, sizes: list[int]) -> dict:
    """每个尺寸独立读取，保留缺失原因，并区分配置别名与逐轮返回的模型。"""
    metrics = {"sizes": {}, "errors": []}
    models = set()
    for size in sizes:
        try:
            data = load_result(RESULTS_DIR, run_id, size)
            if data["success"] and not data["best"]:
                raise ValueError("成功结果缺少 best")
        except (OSError, ValueError, RecursionError) as exc:
            metrics["errors"].append(f"{size}: {exc}")
            metrics["sizes"][size] = {"success": None}
            continue
        metrics["sizes"][size] = _size_metrics(data)
        metrics.setdefault("model", data.get("model"))
        for key in ("git_commit", "git_dirty", "EXPERIMENT_ID", "CONDITION", "REPEAT"):
            metrics.setdefault(key, data["env"].get(key))
        models.update(
            a["model"] for a in data["attempts"] if isinstance(a.get("model"), str)
        )
    metrics["response_models"] = ";".join(sorted(models))
    return metrics


def archive_run(args, run_id: str) -> str | None:
    """把 results/{run_id}/ 复制到 experiments/{exp}/runs/{run_id}/，返回目标路径。"""
    src = os.path.join(RESULTS_DIR, run_id)
    if not os.path.isdir(src):
        return None
    dst = os.path.join(HERE, "experiments", args.exp, "runs", run_id)
    shutil.copytree(src, dst)
    return dst


def _prune_index(run_id: str) -> None:
    """从 results/index.jsonl 剔除某 run 的全部行（失败 run 隔离后，dashboard 不再读它）。"""
    index_path = os.path.join(RESULTS_DIR, "index.jsonl")
    if not os.path.isfile(index_path):
        return
    with (
        index_lock(RESULTS_DIR),
        open(index_path, encoding="utf-8", errors="surrogateescape") as f,
        atomic_text(index_path) as output,
    ):
        for line in f:
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                row = None
            if not isinstance(row, dict) or row.get("run_id") != run_id:
                output.write(line)


def _quarantine_run(args, run_id: str) -> str | None:
    """把失败 run 从 results/{run_id}/ 移到 experiments/{exp}/failed/，并剔除 index 行。

    返回目标路径；results/ 下无此目录则只剔索引并返回 None。
    """
    src = os.path.join(RESULTS_DIR, run_id)
    if not os.path.isdir(src):
        _prune_index(run_id)
        return None
    dst_dir = os.path.join(HERE, "experiments", args.exp, "failed")
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, run_id)
    if os.path.exists(dst):
        dst = os.path.join(dst_dir, f"{run_id}-{uuid.uuid4().hex[:6]}")
    shutil.move(src, dst)
    _prune_index(run_id)
    return dst


def _fmt_sec(v) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.3g}"
    except (TypeError, ValueError):
        return "—"


def _summary_row(
    args,
    cell: dict,
    run_id: str,
    status: str,
    metrics: dict,
    model: str | None,
    note: str,
) -> dict:
    row = {
        "exp_id": args.exp,
        "run_id": run_id,
        "condition": cell["condition"],
        "kb": cell["kb"],
        "repeat": cell["repeat"],
        "model": metrics.get("model") or model or "",
        "response_models": metrics["response_models"],
        "order_seed": args.order_seed,
        "status": status,
        "n_ok": sum(1 for e in metrics["sizes"].values() if e["success"]),
        "n_sizes": len(metrics["sizes"]),
        "git_commit": metrics.get("git_commit") or "",
        "git_dirty": metrics.get("git_dirty"),
    }
    for size, e in metrics["sizes"].items():
        row[f"best_{size}_sec"] = e.get("best_sec")
        row[f"first_{size}_sec"] = e.get("first_sec")
        for key in (
            "attempts_used", "stop_reason",
            "l3_best",
            "l3_last",
            "timing_source",
            "first_source",
            "cards_loaded",
            "applied_cards",
            "candidates",
        ):
            row[f"{size}_{key}"] = e.get(key)
    row["note"] = note
    return row


def run_cell(args, cell):
    """完整负样本不因退出码 1 被重抽；仅异常执行进入隔离与重试。"""
    notes = []
    for attempt in ((1,) if "feedback" in cell else (1, 2)):
        run_id = _run_id(args.exp, cell["condition"], cell["repeat"])
        print(f"attempt={attempt} run_id={run_id}", flush=True)
        rc, error = run_one(args, cell, run_id)
        metrics = read_run_metrics(run_id, cell["sizes"])
        complete = not metrics["errors"]
        success = all(e["success"] for e in metrics["sizes"].values())
        if complete and ((rc == 0 and success) or (rc == 1 and not success)):
            if archive_run(args, run_id) is None:
                raise OSError(f"归档时结果目录丢失：{run_id}")
            status = "ok" if success else "failed"
            if any(e.get("l3_incomplete") for e in metrics["sizes"].values()):
                status = "unverified"
                notes.append("L3 工具未完成，保留结果，不作为内核缺陷统计")
            break
        reason = error or "; ".join(metrics["errors"]) or f"退出码与结果冲突 rc={rc}"
        notes.append(f"{run_id}: {reason}")
        _quarantine_run(args, run_id)
        status = "skipped"
    return _summary_row(
        args, cell, run_id, status, metrics, args.model, " | ".join(notes)
    )


def run_batch(args, cells):
    folder = Path(HERE) / "experiments" / args.exp
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "summary.csv"
    # 排他创建，防止历史汇总被覆盖或两批并发争用同名文件。
    path.touch(exist_ok=False)
    if getattr(args,"abc",False):
        with atomic_text(folder/"abc_plan.json") as stream:
            json.dump({"repeats":args.repeats,"sizes":cells[0]["sizes"],
                       "order_seed":args.order_seed,
                       "order":[[c["condition"],c["repeat"]] for c in cells]},stream,indent=2)
    rows = []
    for i, cell in enumerate(cells, 1):
        print(
            f"[{i}/{len(cells)}] {cell['condition']} repeat={cell['repeat']}",
            flush=True,
        )
        row = run_cell(args, cell)
        rows.append(row)
        with atomic_text(path) as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        bests = " | ".join(_fmt_sec(row[f"best_{s}_sec"]) for s in cell["sizes"])
        print(
            f"    {row['status']} {row['n_ok']}/{row['n_sizes']}  {bests} {row['note']}",
            flush=True,
        )
    print(f"汇总已写：{path}")
    return int(any(row["status"] != "ok" for row in rows))


def main() -> int:
    ap = argparse.ArgumentParser(description="一键跑批 async_eval.py（P0-3）")
    ap.add_argument(
        "--exp",
        default="exp1",
        help="实验 ID（也是 experiments/{exp} 目录名，EXPERIMENT_ID）",
    )
    ap.add_argument("--abc",action="store_true",help="A 独立 / B 反馈 / C 检索反馈，配对 Event，禁止重抽")
    ap.add_argument("--sizes", default="256,512,1024", help="N 或 MxNxK，逗号分隔")
    ap.add_argument("--kb", default="0,1", help="知识库消融取值，逗号分隔（1=开 0=关）")
    ap.add_argument("--repeats", type=int, default=3, help="每个条件的重复次数")
    ap.add_argument(
        "--order-seed", type=int, help="按重复轮分块，使用给定种子随机交错条件"
    )
    ap.add_argument(
        "--model",
        default=None,
        help="MODEL 环境变量（缺省用 async_eval 默认 deepseek-chat）",
    )
    ap.add_argument(
        "--cond",
        default="kb",
        help="条件标签前缀（默认 kb，条件名 = 前缀+kb 值，如 kb0/kb1）",
    )
    ap.add_argument(
        "--topk",
        type=int,
        default=None,
        help="KNOWLEDGE_TOPK 覆盖（缺省用 async_eval 默认 3）",
    )
    ap.add_argument(
        "--run-timeout", type=int, default=1800, help="单个 run 的超时秒数（默认 1800）"
    )
    ap.add_argument(
        "--python",
        default=sys.executable,
        help="运行 async_eval.py 的解释器（默认当前解释器）",
    )
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不真正执行")
    args = ap.parse_args()

    try:
        cells = build_cells(args)
    except ValueError as e:
        print(f"参数错误：{e}", file=sys.stderr)
        return 2
    print(
        f"实验 {args.exp}：{len(cells)} 个 run = "
        f"{len({c['condition'] for c in cells})} 条件 × {args.repeats} 重复，"
        f"尺寸 {args.sizes}，模型 {args.model or '子进程环境/默认配置'}"
    )

    if args.dry_run:
        for i, c in enumerate(cells, 1):
            print(
                f"  [{i:2d}] condition={c['condition']} repeat={c['repeat']} "
                f"kb={c['kb']} FEEDBACK_ENABLED={int(c.get('feedback',True))} KNOWLEDGE_ENABLED={int(c['knowledge_enabled'])}"
            )
        print("（--dry-run：未执行任何子进程）")
        return 0

    try:
        return run_batch(args, cells)
    except FileExistsError as exc:
        print(f"目标已存在，保留原文件，请更换 --exp：{exc.filename}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"实验文件操作失败，停止后续运行：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main() or 0)
