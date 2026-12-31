"""Collect valid training tiles and fit grouped or shared centroids."""

import torch
from torch.nn import functional as F

from ..quant.grouped import distances, grouped_tokens, token_blocks


@torch.no_grad()
def fit_centers(
    task, names, training, micro, tile_rows, sensitivity=None, *, shared=False
):
    samples = {name: [] for name in names}
    hooks = []
    for name in names:

        def collect(module, inputs, output, key=name):
            values = token_blocks(inputs[0], tile_rows)[valid_blocks]
            ids = torch.randint(len(values), (64,), device=values.device)
            samples[key].append(values[ids].float())

        hooks.append(task.model.get_submodule(name).register_forward_hook(collect))
    try:
        for start in range(0, 8 * micro, micro):
            inputs, _ = task.collate([training[i] for i in range(start, start + micro)])
            mask = inputs["attention_mask"].to(task.device).bool()
            valid_blocks = token_blocks(mask.unsqueeze(-1), tile_rows).all(1).flatten()
            task.logits(inputs)
    finally:
        for hook in hooks:
            hook.remove()
    fitted = {}
    for name, batches in samples.items():
        vectors = grouped_tokens(torch.cat(batches), tile_rows)
        if shared:
            # Same samples as the grouped run, pooled into one Lloyd fit per layer.
            vectors = vectors.reshape(1, -1, tile_rows * 16)
        centers = vectors[
            :, torch.linspace(0, vectors.size(1) - 1, 8, device=task.device).long()
        ].clone()
        for _ in range(15):
            membership = (
                F.one_hot(distances(vectors, centers).argmin(-1), 8)
                .float()
                .transpose(1, 2)
            )
            counts = membership.sum(-1, keepdim=True)
            centers = torch.where(
                counts > 0, membership @ vectors / counts.clamp_min(1), centers
            )
        fitted[name] = centers[0] if shared else centers
        if sensitivity is not None:
            sensitivity[name] = distances(vectors, centers).amin(-1).mean().item()
    return fitted
