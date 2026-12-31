"""Load shared-codebook QNLI stages and evaluate QAT and threshold-routed LUTs."""

import json
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch

from ..evaluation.classification import score_split
from ..quant.grouped import GroupedPQ
from ..training.classification import Task, replace

ROOT = Path("runs/qnli-local-bert")


@torch.inference_mode()
def evaluate(task, output, epoch, backend, micro):
    split, rows = next(iter(task.tests.items()))
    scores = score_split(task, rows, micro)
    correct = sum(
        a == b for a, b in zip(scores["labels"], scores["predictions"], strict=True)
    )
    record = dict(epoch=epoch, backend=backend, split=split, correct=correct, **scores)
    if backend == "int8-lut":
        record["evaluation"] = "threshold_lut_qat"
    path = output / f"epoch-{epoch:02d}-{backend}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record) + "\n")
    temp.replace(path)
    print(
        f"epoch={epoch} {backend} {correct}/{len(rows)} = {scores['accuracy']:.4%}",
        flush=True,
    )


@contextmanager
def lut_evaluation(task, layers):
    """Use QAT layers at fixed thresholds without changing optimizer parameters."""
    original = {name: task.model.get_submodule(name) for name in layers}
    routing = {name: layer.routing for name, layer in layers.items()}
    try:
        for name, layer in layers.items():
            if (
                isinstance(layer, GroupedPQ)
                and layer.rate
                and not hasattr(layer, "log_lut_gain")
            ):
                # Enable fake quantization on a copy for pre-LUT checkpoints.
                layer = deepcopy(layer).eval()
                layer.enable_lut_qat()
            layer.routing = "threshold"
            task.model.set_submodule(name, layer)
        yield
    finally:
        for name, layer in layers.items():
            layer.routing = routing[name]
            task.model.set_submodule(name, original[name])


def evaluate_lut(task, layers, output, epoch, micro):
    with lut_evaluation(task, layers):
        evaluate(task, output, epoch, "int8-lut", micro)


def paired(y, before, after):
    pairs = list(zip(y, before, after, strict=True))
    gained = sum(a != t and b == t for t, a, b in pairs)
    lost = sum(a == t and b != t for t, a, b in pairs)
    return dict(gained=gained, lost=lost, delta_pp=100 * (gained - lost) / len(y))


@torch.no_grad()
def load_stage(budget, stage):
    folder = ROOT / f"baseline90-{budget}pp-shared" / stage
    ck = torch.load(
        folder / "checkpoint.pt", map_location="cpu", weights_only=True, mmap=True
    )
    assert ck["stage"] == stage and ck["settings"]["codebook"] == "layer"
    task = Task(
        SimpleNamespace(task="qnli", checkpoint=ROOT / "float"), torch.device("cuda")
    )
    layers = replace(task.model, None, "OrinNano")
    pq = {}
    for key, rate in ck["rates"].items():
        if rate:
            centers = ck["model"][key + ".centers"]
            assert centers.shape == (8, 32) and centers.dtype == torch.float32
            pq[key] = GroupedPQ(layers[key], centers.to(task.device))
            task.model.set_submodule(key, pq[key])
            layers[key] = pq[key]
        layers[key].rate = rate
    task.model.load_state_dict(ck["model"], strict=True)
    task.model.eval()
    n = sum(m.rate == 0.7 for m in pq.values())
    assert all(torch.isfinite(m.gamma) for m in pq.values() if m.rate == 0.7)
    report = dict(
        source=str(folder),
        c1=n,
        c2=len(pq) - n,
        gpu=torch.cuda.get_device_name(),
        torch_version=str(torch.__version__),
        micro=8,
    )
    report["c0"] = "qat"
    return task, layers, pq, report, ck["epoch"]


@torch.inference_mode()
def evaluate_joint(task, layers, pq, output, baseline):
    hits = {
        k: torch.zeros((), device=task.device, dtype=torch.long)
        for k, m in pq.items()
        if m.rate == 0.7
    }
    totals = dict.fromkeys(hits, 0)

    def observe(key):
        def count(mask):
            hits[key].add_(mask.sum())
            totals[key] += mask.numel()

        return count

    with lut_evaluation(task, layers):
        try:
            for name in hits:
                task.model.get_submodule(name).observe_mask = observe(name)
            s = score_split(task, next(iter(task.tests.values())), 8)
        finally:
            for name in hits:
                del task.model.get_submodule(name).observe_mask
    assert len(s["labels"]) == 5463 and s["labels"] == baseline["labels"]
    s["evaluation"] = "threshold_lut_qat"
    s["routing"] = {k: dict(pq=int(hits[k]), total=totals[k]) for k in hits}
    (output / "validation.json").write_text(json.dumps(s) + "\n")
    return dict(
        accuracy=s["accuracy"],
        c1_pq=sum(int(v) for v in hits.values()) / sum(totals.values())
        if hits
        else 0.0,
        comparison=paired(s["labels"], baseline["predictions"], s["predictions"]),
    )
