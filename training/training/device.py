"""Device checks for single-GPU training."""

import os

import torch


def single_gpu():
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if (
        not visible
        or "," in visible
        or int(os.getenv("WORLD_SIZE", "1")) != 1
        or torch.cuda.device_count() != 1
    ):
        raise RuntimeError(
            "training requires one visible CUDA GPU, one process and explicit CUDA_VISIBLE_DEVICES"
        )
    torch.cuda.set_device(0)
    return torch.device("cuda:0")
