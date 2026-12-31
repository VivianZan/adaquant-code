"""Score a classification split and optionally resume from saved predictions."""

import hashlib
import json
import os

import numpy as np
import torch

from ..data.glue import metrics


def score_split(
    task, data, micro, progress_interval=0, checkpoint=None, signature=None
):
    actual, predicted = [], []
    count = len(data)
    committed = seen = 0
    digest = hashlib.sha256()
    if checkpoint is not None and checkpoint.is_file():
        previous = json.loads(checkpoint.read_text())
        if previous["signature"] != signature:
            raise ValueError(
                "evaluation checkpoint belongs to a different model or input"
            )
        actual, predicted = previous["labels"], previous["predictions"]
        if (
            len(actual) != len(predicted)
            or len(actual) > count
            or (len(actual) != count and len(actual) % micro)
        ):
            raise ValueError("evaluation checkpoint contains an incomplete batch")
        committed = len(actual)
    for inputs, y in task.loader(data, micro):
        if checkpoint is not None:
            items = {"images": inputs} if torch.is_tensor(inputs) else dict(inputs)
            for name, value in sorted({**items, "labels": y}.items()):
                digest.update(str((name, list(value.shape), value.dtype)).encode())
                digest.update(value.detach().cpu().contiguous().numpy().view(np.uint8))
            seen += len(y)
            if seen <= committed:
                if seen == committed and digest.hexdigest() != previous["input_sha256"]:
                    raise ValueError(
                        "completed input batches differ from the evaluation checkpoint"
                    )
                continue
        logits = task.logits(inputs)
        pred = logits.flatten() if task.task == "stsb" else logits.argmax(-1)
        actual.extend(y.tolist())
        predicted.extend(pred.tolist())
        if progress_interval and (
            len(actual) % progress_interval == 0 or len(actual) == count
        ):
            if checkpoint is not None:
                tmp = checkpoint.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(
                    json.dumps(
                        dict(
                            signature=signature,
                            input_sha256=digest.hexdigest(),
                            labels=actual,
                            predictions=predicted,
                        )
                    )
                )
                tmp.replace(checkpoint)
            print(f"{len(actual)}/{count}", flush=True)
    return dict(
        samples=len(actual),
        **metrics(task.task, actual, predicted),
        labels=actual,
        predictions=predicted,
    )
