"""Evaluate task-specific BERT-base checkpoints on all labeled GLUE validation rows."""

import argparse
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.stats import pearsonr, spearmanr
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from .glue_data import TASKS

COLUMNS = {
    "sst2": ("sentence",),
    "qqp": ("question1", "question2"),
    "mrpc": ("sentence1", "sentence2"),
    "stsb": ("sentence1", "sentence2"),
    "mnli": ("premise", "hypothesis"),
    "qnli": ("question", "sentence"),
}


def tokenize_rows(task, batch, tok, device):
    texts = [batch[c] for c in COLUMNS[task]]
    return tok(
        *texts, return_tensors="pt", truncation=True, padding=True, max_length=256
    ).to(device)


def dataset_order_logits(task, logits):
    # TextAttack MNLI uses contradiction, entailment, neutral. GLUE uses
    # entailment, neutral, contradiction.
    return logits[..., [1, 2, 0]] if task == "mnli" else logits


def metrics(task, actual, predicted):
    actual = np.array(actual)
    predicted = np.array(predicted)
    if task == "stsb":
        return dict(
            pearson=float(pearsonr(actual, predicted).statistic),
            spearman=float(spearmanr(actual, predicted).statistic),
        )
    result = {"accuracy": float((actual == predicted).mean())}
    if task in ("qqp", "mrpc"):
        correct_positives = ((actual == 1) & (predicted == 1)).sum()
        result["f1"] = float(
            2 * correct_positives / max(1, (actual == 1).sum() + (predicted == 1).sum())
        )
    return result


@torch.inference_mode()
def evaluate(task, model, tok, batches, device):
    preds = []
    labels = []
    model.eval()
    for batch in batches:
        output = dataset_order_logits(
            task, model(**tokenize_rows(task, batch, tok, device)).logits
        )
        pred = output.flatten() if task == "stsb" else output.argmax(-1)
        preds.extend(pred.float().cpu().tolist())
        labels.extend(batch["label"])
    return dict(rows=len(labels), **metrics(task, labels, preds))


def run(args):
    args.output.mkdir(exist_ok=True, parents=True)
    for task in args.tasks:
        root = args.models / task
        model = (
            AutoModelForSequenceClassification.from_pretrained(
                root, local_files_only=True
            )
            .to(args.device)
            .eval()
        )
        tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
        for split in sorted((args.data / task).glob("validation*.parquet")):
            batches = (
                b.to_pydict()
                for b in pq.ParquetFile(split).iter_batches(batch_size=args.batch)
            )
            stats = evaluate(task, model, tok, batches, args.device)
            stats.update(
                task=task,
                model=str(root),
                device=args.device,
                dtype=str(next(model.parameters()).dtype),
                max_tokens=256,
                split=split.name,
            )
            (
                args.output / (task + "-" + split.name.replace(".parquet", ".json"))
            ).write_text(json.dumps(stats, indent=2))
            print(task, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--data", type=Path, default=Path("data/glue"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=16)
    run(p.parse_args())
