"""Single-context BERT QNLI llama.cpp inference. No Python ML framework needed."""

import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import threading
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_lock = threading.Lock()
FIELDS = ("input_ids", "token_type_ids", "attention_mask")
MAPPING = {
    "attention.self.query": "attn_q",
    "attention.self.key": "attn_k",
    "attention.self.value": "attn_v",
    "attention.output.dense": "attn_output",
    "output.dense": "ffn_down",
}


def repack_w4(packed):
    """TVM ballot UQ layout [K/16, N, 2] with lanes (k, k+4)."""
    n, half_k = packed.shape
    x = packed.reshape(n, half_k // 4, 4)
    codes = np.stack((x & 15, x >> 4), axis=-1).reshape(n, -1, 8)
    words = (codes[:, :, :4] | (codes[:, :, 4:] << 4)).copy().view("<i4")
    return words.reshape(n, -1, 2).transpose(1, 0, 2).copy()


def route_params(a, mode):
    centers = a["centers"].astype(np.float32) * a.get("center_scale", 1)
    # The grouped INT8 MaskGen expects the activation and centers on the same grid.
    if mode == 1:
        scale = float(a["a_scale"].item())
    elif "center_scale" in a:
        scale = float(a["center_scale"].item())
    else:
        scale = float(np.max(np.abs(centers))) / 127 or 1.0
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid activation scale")
    limit = np.iinfo(np.int32).max
    if mode == 1:
        gamma = float(a["gamma"].item())
        limit = -1 if gamma > 0 else min(limit, int((gamma / scale) ** 2))
    heads = np.clip(np.rint(centers / scale), -127, 127).astype(np.int8)
    return heads, np.array([limit], np.int32), np.array([scale], np.float32)


def handoff_mode():
    mode = os.getenv("AQ_INT8_HANDOFF", "input")
    if mode not in ("off", "input", "full"):
        raise ValueError("AQ_INT8_HANDOFF must be off, input or full")
    return mode


def load_kernels(lib):
    folder = ROOT / "bin/tir"
    records = json.loads((folder / "launch.json").read_text())
    ptr = ct.POINTER(ct.c_int)
    lib.aq_load_tir.argtypes = [ct.c_int, ct.c_int, ct.c_char_p, ct.c_char_p, ptr, ptr, ct.c_int]
    kernels = (("maskgen", 6), ("pq", 3), ("uq", 10), ("pq_final", 7), ("maskgen_c2", 5))
    handoff = handoff_mode()
    if handoff != "off":
        kernels += (("int8_mask", 4),)
        if handoff == "full":
            kernels += (("int8_uq", 7), ("int8_final", 4))
    for k in (768, 3072):
        for slot, (name, count) in enumerate(kernels):
            entry = records[str(k)][name]
            path = folder / f"aq_{name}_{k}.cubin"
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"CUDA module checksum mismatch: {path}")
            if sorted(entry["order"]) != list(range(count)) or len(entry["dims"]) != 6:
                raise ValueError(f"Unexpected launch metadata: {path}")
            code = lib.aq_load_tir(k, slot, bytes(path), entry["symbol"].encode(),
                                   (ct.c_int * 6)(*entry["dims"]),
                                   (ct.c_int * count)(*entry["order"]), count)
            if code:
                raise RuntimeError(f"Could not load {path}: CUDA error {code}")


def check(spec, arrays):
    mode, k, n = spec["mode"], spec["K"], spec["N"]
    if (mode, k, n) not in {
        ("C1", 768, 768),
        ("C1", 3072, 768),
        ("C2", 768, 768),
        ("C2", 3072, 768),
    }:
        raise ValueError(spec)
    shapes = {"bias": (n,)}
    if mode != "C2":
        shapes.update(a_scale=(1,), w_scale=(n,), packed=(n, k // 2))
    if (spec["tm"], spec["tk"]) != (2, 16):
        raise ValueError(spec)
    shapes.update(centers=(8, 2, 16), lut=(8, k // 16, 2, n), lut_scale=(n,))
    if "center_scale" in arrays:
        shapes["center_scale"] = (1, 1, 1)
    if mode == "C1":
        shapes["gamma"] = (1,)
    types = dict(lut=np.int8, packed=np.uint8)
    if "center_scale" in arrays:
        types["centers"] = np.int8
    for key, shape in shapes.items():
        if arrays[key].shape != shape or arrays[key].dtype != types.get(key, np.float32):
            raise ValueError(f"Invalid {key} for {spec}")


def load_native():
    folder = ROOT / "bin"
    for name in ("libggml-base", "libggml-cuda", "libggml-cpu", "libggml", "libllama"):
        ct.CDLL(str(folder / (name + ".so")), mode=ct.RTLD_GLOBAL)
    lib = ct.CDLL(str(folder / "session.so"))
    P = ct.c_void_p
    lib.aq_buffer.argtypes = [P, ct.c_size_t]
    lib.aq_buffer.restype = P
    lib.aq_register.argtypes = [ct.c_char_p, ct.POINTER(P), ct.c_int, ct.c_int]
    lib.aq_register.restype = None
    lib.aq_open.argtypes = [ct.c_char_p]
    lib.aq_forward.argtypes = [P, P]
    lib.aq_verify.argtypes = []
    lib.aq_close.restype = None
    return lib


def register(lib, name, spec, scales, zero):
    layer, kind = name.split(".", 4)[3:]
    key = f"blk.{layer}.{MAPPING[kind]}.weight".encode()
    with np.load(ROOT / "model" / "weights" / (name + ".npz"), allow_pickle=False) as z:
        a = dict(z)
    if name in scales:
        a.setdefault("output_scale", scales[name])
    params = prepare(lib, spec, a, zero=zero)
    lib.aq_register(key, params, spec["K"], int(spec["mode"][1]))


def prepare(lib, spec, a, *, zero=None):
    check(spec, a)
    mode = int(spec["mode"][1])
    k = spec["K"]

    def buf(size, data=None):
        p = lib.aq_buffer(data, size)
        if not p:
            raise MemoryError(f"CUDA allocation failed for {spec}")
        return p

    def gpu(x):
        arr = np.ascontiguousarray(x)
        return buf(arr.nbytes, arr.ctypes.data)

    params = (ct.c_void_p * 15)()
    heads, cutoff, scale = route_params(a, mode)
    params[1] = gpu(np.broadcast_to(heads, (k // 16, 8, 2, 16)))
    params[2] = gpu(cutoff)
    params[3] = gpu(scale)
    params[5] = gpu(a["lut"].transpose(1, 0, 3, 2))
    # Divide the PQ and UQ scales by the same output step before rounding their sum.
    step = a.get("output_scale", 1 / 32)
    out_scale = np.broadcast_to(np.asarray(step, np.float32).reshape(-1), (768,))
    if not np.isfinite(out_scale).all() or np.any(out_scale <= 0):
        raise ValueError("Invalid output scale")
    params[7] = gpu(a["lut_scale"] / out_scale)
    params[10] = buf(64 * (k // 16))
    params[11] = gpu(out_scale)
    params[12] = buf(128 * 768 * 4)
    params[13] = zero or gpu(np.zeros((128, 768), np.float32))
    if mode == 1 or handoff_mode() != "off":
        params[9] = buf(128 * k)
    if mode == 1:
        params[4] = gpu(repack_w4(a["packed"]))
        params[6] = gpu(a["w_scale"] * a["a_scale"] / out_scale)
        params[14] = buf(128 * 768 * 4)
    return params


def pack(row):
    row = np.asarray(row)
    if row.ndim != 2 or row.shape[0] != 3 or not row.shape[1] or row.dtype.kind not in "iu":
        raise ValueError("Expected integer array [3, sequence_length]")
    if (
        row.min() < 0
        or row[0].max() >= 30522
        or row[1:].max() > 1
        or not row[2].any()
        or row[2, 128:].any()
    ):
        raise ValueError("Invalid token, type or mask, or active tokens beyond 128")
    inputs = np.zeros((3, 128), np.int32)
    inputs[:, : min(row.shape[1], 128)] = row[:, :128]
    return inputs


class Session:
    """Use as a context manager. Calls are serialized by the caller."""

    def __init__(self):
        if not _lock.acquire(False):
            raise RuntimeError("One active session per process")
        self.lib = None
        try:
            self.lib = load_native()
            status = self.lib.aq_open(bytes(ROOT / "bin/bert.gguf"))
            if status:
                raise RuntimeError(f"aq_open failed {status}")
            load_kernels(self.lib)
            scales = {}
            path = ROOT / "output_scales.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as z:
                    scales = dict(z)
            zeros = np.zeros((128, 768), np.float32)
            zero = self.lib.aq_buffer(zeros.ctypes.data, zeros.nbytes)
            if not zero:
                raise MemoryError("Cannot allocate zero residual")
            specs = json.loads((ROOT / "model/layers.json").read_text())
            if len(specs) != 72:
                raise ValueError("Expected 72 projections")
            self.counts = {
                m: sum(s["mode"] == m for s in specs.values()) for m in ("C0", "C1", "C2")
            }
            for name, spec in specs.items():
                if spec["mode"] != "C0":
                    register(self.lib, name, spec, scales, zero)
            self.ready = False
        except BaseException:
            if self.lib:
                self.lib.aq_close()
            _lock.release()
            raise

    def close(self):
        if self.lib:
            self.lib.aq_close()
            self.lib = None
            _lock.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __call__(self, row):
        if not self.lib:
            raise RuntimeError("Session closed")
        inputs = pack(row)

        def forward():
            y = np.empty(2, np.float32)
            code = self.lib.aq_forward(inputs.ctypes.data, y.ctypes.data)
            if code:
                raise RuntimeError(f"llama_encode failed {code}")
            return y

        if not self.ready:
            ref = forward()
            code = self.lib.aq_verify()
            if code:
                raise RuntimeError(f"Incomplete GGML substitution {code}")
            np.testing.assert_array_equal(forward(), ref)
            np.testing.assert_array_equal(forward(), ref)
            self.ready = True
            return ref
        return forward()
