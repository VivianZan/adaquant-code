"""Load packaged, measured TVM PrimFuncs for the signed A8/W4 GEMM interface."""

import hashlib
import json
from pathlib import Path

import tvm


def cuda_thread_limit(target):
    return min(target.max_num_threads,
               int(target.attrs.get("max_threads_per_block", target.max_num_threads)))


def load_a8w4(shape, target, names, *, root=None):
    """Return compatible registered kernels. Callers schedule missing kernels locally."""
    target = tvm.target.Target(target)
    if target.kind.name != "cuda":
        return {}
    registry = Path(__file__).parent if root is None else Path(root)
    directory = registry / "a8w4" / target.arch / "_".join(map(str, shape))
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        return {}
    entry = json.loads(manifest.read_text())
    saved_target = tvm.target.Target(entry["target"])
    if (entry["interface"] != "a8w4" or tuple(entry["shape"]) != tuple(shape)
            or saved_target.kind.name != "cuda" or saved_target.arch != target.arch):
        raise ValueError(f"Operator manifest does not match the requested workload: {manifest}")

    kernels = {}
    thread_limit = cuda_thread_limit(target)
    for name in names:
        record = entry["kernels"].get(name)
        if record is None or record["threads_per_block"] > thread_limit:
            continue
        path = directory / (name + ".tir.json")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != record["tir_sha256"]:
            raise ValueError(f"Operator checksum mismatch: {path}")
        kernels[name] = tvm.ir.load_json(data.decode())
    return kernels
