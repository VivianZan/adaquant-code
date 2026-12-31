"""AdaQuant + llama.cpp inference and synchronous batch-one timing."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
from e2e.runtime import Session, ROOT, FIELDS, handoff_mode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["infer", "sample", "bench", "validate"])
    p.add_argument("--input", type=Path)
    p.add_argument("--row", type=int)
    p.add_argument("--question")
    p.add_argument("--sentence")
    p.add_argument("--warmup", type=int, default=62)
    p.add_argument("--iters", type=int, default=120)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument(
        "--standard-input",
        action="store_true",
        help="Historical timing only: segment 0, no padding mask",
    )
    args = p.parse_args()
    bench = args.command == "bench"
    if args.standard_input and not bench:
        p.error("--standard-input is for bench only")
    if args.warmup < 1 or min(args.iters, args.rounds) < 1:
        p.error("Expected positive counts")
    if args.question is not None or args.sentence is not None:
        if not (args.question and args.sentence) or args.input or args.command != "infer":
            p.error("Supply both texts for infer")
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(ROOT / "model/tokenizer.json"))
        tok.no_padding()
        tok.no_truncation()
        enc = tok.encode(args.question, args.sentence)
        rows = [np.asarray([enc.ids, enc.type_ids, enc.attention_mask])]
    else:
        path = args.input or ROOT / "model" / (
            "validation.npz" if bench or args.command == "validate" else "sample.npz"
        )
        index = args.row if args.row is not None else 5434 if bench and not args.input else 0
        with np.load(path, allow_pickle=False) as z:
            if args.command == "validate":
                rows = np.stack([z[k] for k in FIELDS], axis=1)
                labels = z["labels"]
                ref = z["reference_predictions"]
            elif args.command == "sample":
                rows = np.stack([z[k] for k in FIELDS], axis=1)
                ref = z["logits"]
            else:
                rows = [np.stack([z[k][index] for k in FIELDS])]
    with Session() as session:
        result = {"layers": session.counts,
                  "projection_kernel_launches": 3 * session.counts["C1"] + 2 * session.counts["C2"]}
        row = rows[0]
        if args.command == "validate":
            available = ~rows[:, 2, 128:].any(axis=1)
            y = np.stack([session(r) for r in rows[available]]).argmax(1)
            result.update(
                samples=len(y),
                excluded=int((~available).sum()),
                accuracy=float(np.mean(y == labels[available])),
                reference_accuracy=float(np.mean(ref[available] == labels[available])),
                changes_vs_export=int(np.sum(y != ref[available])),
            )
        elif args.command == "sample":
            y = np.stack([session(r) for r in rows])
            result.update(
                predictions=y.argmax(1).tolist(),
                changes_vs_export=int((y.argmax(1) != ref.argmax(1)).sum()),
                max_abs=float(np.max(abs(y - ref))),
            )
        elif bench:
            if args.standard_input:
                if row[2, 128:].any():
                    p.error("Too long")
                row = row[:, :128].copy()
                if row.shape != (3, 128):
                    p.error("Expected 128 positions")
                row[1] = 0
                row[2] = 1
            times = []
            for _ in range(args.rounds):
                for _ in range(args.warmup):
                    session(row)
                for _ in range(args.iters):
                    t = time.perf_counter_ns()
                    y = session(row)
                    times.append((time.perf_counter_ns() - t) * 1e-6)
            result.update(
                mean_ms=float(np.mean(times)),
                p50_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)),
                requests=len(times),
                logits=y.tolist(),
                standard_input=args.standard_input,
                int8_handoff=handoff_mode(),
                row=index,
            )
        else:
            y = session(row)
            result.update(logits=y.tolist(), prediction=int(y.argmax()))
        print(json.dumps(result))


if __name__ == "__main__":
    main()
