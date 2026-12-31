"""Create a GGUF for the fused backend. C2 has no dense matrix."""

from pathlib import Path
import json
import gguf
import numpy as np


def pack_channel_q4(codes, scales):
    """Encode signed INT4 [out, in] without changing its integer values."""
    codes = np.asarray(codes)
    scales = np.asarray(scales)
    if codes.ndim != 2 or codes.shape[1] % 32 or codes.dtype != np.int8:
        raise ValueError("Expected signed int8 storage with K divisible by 32")
    if scales.shape != (codes.shape[0],) or np.any(codes < -8) or np.any(codes > 7):
        raise ValueError("Expected one scale per row and INT4 codes in [-8, 7]")
    d = scales.astype("<f2")
    if not np.isfinite(d).all() or np.any((scales != 0) & (d == 0)):
        raise ValueError("Channel scale cannot be stored in Q4_0")
    n = len(codes)
    q = (codes.reshape(n, -1, 32) + 8).astype(np.uint8)
    blocks = np.empty((n, q.shape[1], 18), dtype=np.uint8)
    blocks[:, :, :2] = d.reshape(n, 1).view(np.uint8)[:, None, :]
    blocks[:, :, 2:] = q[:, :, :16] | (q[:, :, 16:] << 4)
    return blocks.reshape(n, -1)


def from_export(array):
    p = array["packed"]
    raw = np.stack((p & 15, p >> 4), axis=-1).reshape(len(p), -1)
    return pack_channel_q4((raw.astype(np.int8) ^ 8) - 8, array["w_scale"])


root = Path("model")
pending = {}
specs = json.loads((root / "layers.json").read_text())
names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.BERT, 12)
vocab = (root / "vocab.txt").read_text().splitlines()
Q = gguf.GGMLQuantizationType
w = gguf.GGUFWriter(Path("bin/bert.gguf"), "bert")
w.add_name("AdaQuant QNLI - requires C1/C2 backend")
w.add_context_length(512)
w.add_embedding_length(768)
w.add_feed_forward_length(3072)
w.add_block_count(12)
w.add_head_count(12)
w.add_head_count_kv(12)
w.add_layer_norm_eps(1e-12)
w.add_causal_attention(False)
w.add_pooling_type(gguf.PoolingType.RANK)
w.add_classifier_output_labels(["entailment", "not_entailment"])
w.add_tokenizer_model("bert")
w.add_token_type_count(2)
# The benchmark supplies pre-tokenized IDs. Preserve distinct WordPiece strings.
w.add_token_list(vocab)
w.add_token_types(
    [2 if t == "[UNK]" else 3 if t.startswith("[") and t.endswith("]") else 1 for t in vocab]
)
w.add_file_type(2)
w.add_quantization_version(2)
# Keep layers 0 and 11 separate to match the standard 128-token layout.
merge = {
    f"blk.{i}"
    for i in range(1, 11)
    if all(
        specs[f"bert.encoder.layer.{i}.attention.self.{part}"]["mode"] == "C0"
        for part in ("query", "key", "value")
    )
}


def add(name, a, proj=False):
    if name.startswith("bert.pooler.dense."):
        key = name.replace("bert.pooler.dense.", "cls.")
    elif name.startswith("classifier."):
        key = name.replace("classifier.", "cls.output.")
    else:
        key = names.get_name(name.removeprefix("bert."), try_suffixes=(".weight", ".bias"))
    assert key and np.isfinite(a).all(), name
    if key.rsplit(".", 2)[0] in merge and key.split(".")[-2] in {"attn_q", "attn_k", "attn_v"}:
        base, part, suffix = key.rsplit(".", 2)
        key = base + ".attn_qkv." + suffix
        group = pending.setdefault(key, {})
        group[part[-1]] = a
        if len(group) < 3:
            return
        a = np.concatenate([group[c] for c in "qkv"])
        del pending[key]

    if proj:
        w.add_tensor(key, np.ascontiguousarray(a), raw_dtype=Q.Q4_0)
    else:
        dtype = Q.F16 if key in ("token_embd.weight", "cls.weight") else Q.F32
        w.add_tensor(
            key, gguf.quantize(np.ascontiguousarray(a, np.float32), dtype), raw_dtype=dtype
        )


with np.load(root / "other_weights.npz", allow_pickle=False) as other:
    for k, v in other.items():
        add(k, v)
for name, spec in specs.items():
    with np.load(root / "weights" / (name + ".npz"), allow_pickle=False) as z:
        if spec["mode"] == "C2":
            # Shape placeholder only. The session verifies every substitution before returning logits.
            weight = np.zeros((spec["N"], spec["K"] // 32 * 18), dtype=np.uint8)
        else:
            weight = from_export(z)
        add(name + ".weight", weight, True)
        add(name + ".bias", z["bias"])
assert not pending
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
