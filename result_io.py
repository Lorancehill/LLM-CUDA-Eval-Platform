"""批跑和看板共用的结果读取与原子文件操作。只依赖标准库。"""

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

from eval_logic import valid_duration, validate_id
from gemm_shape import key as shape_key


@contextmanager
def atomic_text(path):
    """写完并关闭后才替换目标，失败时保留上一版。"""
    path = Path(path)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, encoding="utf-8", newline="", errors="surrogateescape", delete=False
        ) as stream:
            tmp = Path(stream.name)
            yield stream
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def load_result(root, run_id, size):
    """兼容早期无 schema_version 的结果。拒绝串号和结构损坏的记录。"""
    folder = Path(root) / validate_id(run_id)
    path = folder / f"{shape_key(size)}.json"
    if folder.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("结果缺失或路径异常")
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or type(data.get("success")) is not bool:
        raise ValueError("结果缺少有效的 success")
    if data.get("run_id", run_id) != run_id or data.get("matrix_size", size) != size:
        raise ValueError("run_id 或 matrix_size 不匹配")
    for key in ("env", "best", "knowledge"):
        if data.get(key) is None:
            data[key] = {}
        if not isinstance(data[key], dict):
            raise ValueError(f"{key} 必须是对象")  # noqa: TRY004 - 统一表示文件内容损坏
    attempts = data.setdefault("attempts", [])
    if not isinstance(attempts, list) or not all(isinstance(a, dict) for a in attempts):
        raise ValueError("attempts 格式错误")
    return data


def timing(record, fallback="time_sec"):
    if record.get("timing_source") in ("paired_event_v1", "paired_event_v2"):
        value = valid_duration(record.get(fallback))
        return (value, record["timing_source"]) if value is not None else (None, None)
    ncu = valid_duration(record.get("ncu_time_sec"))
    if ncu is not None:
        return ncu, "ncu"
    reported = valid_duration(record.get(fallback))
    return (reported, "self") if reported is not None else (None, None)
