"""Cache unpadded BERT inputs once and retain the original minibatch padding."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import tokenizers
import torch
import transformers
from transformers import AutoTokenizer, BatchEncoding

from .glue import COLUMNS


def source_key(path, task, tokenizer):
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    # The fast tokenizer records the last call's padding/truncation in its state.
    for key in ("padding", "truncation"):
        backend.pop(key, None)
    return dict(
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        tokenizer_sha256=hashlib.sha256(
            json.dumps(backend, sort_keys=True).encode()
        ).hexdigest(),
        transformers=transformers.__version__,
        tokenizers=tokenizers.__version__,
        columns=list(COLUMNS[task]),
        task=task,
        max_length=256,
        truncation_side=tokenizer.truncation_side,
        padding_side=tokenizer.padding_side,
        pad_id=tokenizer.pad_token_id,
        pad_type_id=tokenizer.pad_token_type_id,
    )


def cache_path(source):
    return source.parent / "tokens" / (source.stem + ".arrow")


class TokenRows:
    def __init__(self, table, source):
        self.source = source
        ids = table["input_ids"].combine_chunks()
        types = table["token_type_ids"].combine_chunks()
        self.offsets = ids.offsets.to_numpy()
        if not np.array_equal(self.offsets, types.offsets.to_numpy()):
            raise ValueError("token and token-type lengths differ")
        self.ids = ids.values.to_numpy()
        self.types = types.values.to_numpy()
        self.labels = table["label"].combine_chunks().to_numpy()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        i = int(i)
        if i < 0:
            i += len(self)
        if i < 0 or i >= len(self):
            raise IndexError(i)
        start, stop = self.offsets[i : i + 2]
        return {
            "input_ids": self.ids[start:stop],
            "token_type_ids": self.types[start:stop],
            "label": self.labels[i].item(),
        }


def load_cached(source, task, tokenizer):
    path = cache_path(source)
    if not path.exists():
        return None
    with pa.memory_map(str(path), "r") as stream:
        reader = ipc.open_file(stream)
        identity = json.loads(reader.schema.metadata[b"adaquant"])
        if identity != source_key(source, task, tokenizer):
            return None
        table = reader.read_all()
    if len(table) != pq.ParquetFile(source).metadata.num_rows:
        raise ValueError(f"incomplete cached GLUE split {path}")
    return TokenRows(table, source)


def collate_tokens(rows, tokenizer):
    width = max(len(row["input_ids"]) for row in rows)
    shape = (len(rows), width)
    ids = np.full(shape, tokenizer.pad_token_id, dtype=np.int64)
    types = np.full(shape, tokenizer.pad_token_type_id, dtype=np.int64)
    mask = np.zeros(shape, dtype=np.int64)
    for i, row in enumerate(rows):
        length = len(row["input_ids"])
        part = (
            slice(0, length)
            if tokenizer.padding_side == "right"
            else slice(width - length, width)
        )
        ids[i, part], types[i, part], mask[i, part] = (
            row["input_ids"],
            row["token_type_ids"],
            1,
        )
    inputs = BatchEncoding(
        {
            n: torch.from_numpy(v)
            for n, v in (
                ("input_ids", ids),
                ("token_type_ids", types),
                ("attention_mask", mask),
            )
        }
    )
    return inputs, torch.tensor([r["label"] for r in rows])


def build(source, task, tokenizer):
    raw = pq.ParquetFile(source)
    target = cache_path(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    key = source_key(source, task, tokenizer)
    schema = pa.schema(
        [
            ("input_ids", pa.list_(pa.int32())),
            ("token_type_ids", pa.list_(pa.int8())),
            raw.schema_arrow.field("label"),
        ],
        metadata={b"adaquant": json.dumps(key).encode()},
    )
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with (
            pa.OSFile(str(tmp_path), "wb") as sink,
            ipc.new_file(sink, schema) as writer,
        ):
            for batch in raw.iter_batches(
                batch_size=1024, columns=[*COLUMNS[task], "label"]
            ):
                texts = [batch.column(c).to_pylist() for c in COLUMNS[task]]
                enc = tokenizer(
                    *texts,
                    truncation=True,
                    max_length=256,
                    padding=False,
                    return_attention_mask=False,
                )
                writer.write_batch(
                    pa.record_batch(
                        [
                            pa.array(enc["input_ids"], type=schema[0].type),
                            pa.array(enc["token_type_ids"], type=schema[1].type),
                            batch.column("label"),
                        ],
                        schema=schema,
                    )
                )
        os.replace(tmp_path, target)
    finally:
        tmp_path.unlink(missing_ok=True)


def verify(source, task, tokenizer, cached):
    raw = pq.read_table(source)
    rng = np.random.default_rng(42)
    lengths = np.diff(cached.offsets)
    indices = [
        0,
        len(cached) - 1,
        int(lengths.argmax()),
        int(lengths.argmin()),
        *rng.integers(len(cached), size=min(59, len(cached))).tolist(),
    ]
    for start in range(0, len(indices), 8):
        ix = indices[start : start + 8]
        batch = raw.take(ix)
        expected = tokenizer(
            *[batch[c].to_pylist() for c in COLUMNS[task]],
            truncation=True,
            max_length=256,
            padding=True,
            return_tensors="pt",
        )
        real, labels = collate_tokens([cached[i] for i in ix], tokenizer)
        if expected.keys() != real.keys():
            raise ValueError("tokenizer fields disagree")
        for k in expected:
            torch.testing.assert_close(real[k], expected[k], rtol=0, atol=0)
        torch.testing.assert_close(
            labels, torch.tensor(batch["label"].to_pylist()), rtol=0, atol=0
        )
    return dict(
        rows=len(cached),
        tokens=int(cached.offsets[-1]),
        maximum_length=int(lengths.max()),
        verification_rows=len(set(indices)),
        sha256=hashlib.sha256(cache_path(source).read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", choices=COLUMNS, default=list(COLUMNS))
    parser.add_argument("--root", type=Path, default=Path("data/glue"))
    args = parser.parse_args()
    for task in args.tasks:
        tok = AutoTokenizer.from_pretrained(
            Path("models") / task, local_files_only=True
        )
        records = {}
        for source in sorted((args.root / task).glob("*.parquet")):
            start = time.monotonic()
            cached = load_cached(source, task, tok)
            if cached is None:
                build(source, task, tok)
                cached = load_cached(source, task, tok)
            records[source.name] = verify(source, task, tok, cached)
            print(
                task,
                source.name,
                len(cached),
                round(time.monotonic() - start, 2),
                flush=True,
            )
        (args.root / task / "tokens/verification.json").write_text(
            json.dumps(records, indent=2) + "\n"
        )
