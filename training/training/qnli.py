"""Epoch training and atomic checkpoint writes for BERT-QNLI QAT."""

import json
import math

import torch


def atomic_save(data, path):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def train_epoch(
    task,
    loader,
    layers,
    names,
    optimizer,
    params,
    effective,
    lr,
    epoch,
    epochs,
    step,
    output,
):
    seen = 0
    optimizer.zero_grad(set_to_none=True)
    for i, (inputs, labels) in enumerate(loader):
        fraction = (epoch - 1 + i / len(loader)) / epochs
        for name in names:
            layers[name].temperature = 0.05**fraction
        loss = task.loss(inputs, labels)
        (loss * len(labels)).backward()
        seen += len(labels)
        if seen < effective and i + 1 < len(loader):
            continue
        grads = [p.grad for p in params if p.grad is not None]
        torch._foreach_mul_(grads, 1 / seen)
        torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        optimizer.param_groups[0]["lr"] = lr * (1 + math.cos(math.pi * fraction)) / 2
        if step == 0:
            checked = {
                "classifier": task.model.classifier.weight,
                "embeddings": task.model.bert.embeddings.word_embeddings.weight,
            }
            if names:
                checked.update(
                    pq_weight=layers[names[0]].weight,
                    pq_centers=layers[names[0]].centers,
                )
            before = {key: p.detach().clone() for key, p in checked.items()}
        optimizer.step()
        if step == 0:
            deltas = {
                key: (p.detach() - before[key]).abs().max().item()
                for key, p in checked.items()
            }
            if min(deltas.values()) <= 0:
                raise RuntimeError(f"missing parameter update: {deltas}")
            (output / "first-update.json").write_text(json.dumps(deltas, indent=2))
            del before
        optimizer.zero_grad(set_to_none=True)
        seen = 0
        step += 1
        if step == 1 or step % 256 == 0:
            print(f"epoch={epoch} step={step} loss={loss.item():.5f}", flush=True)
    return step
