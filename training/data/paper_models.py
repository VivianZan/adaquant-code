"""Pinned public checkpoints for ViT and task-specific BERT classifiers."""

import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi
from .hub import fetch_file


CHECKPOINTS = {
    "vit-imagenet": (
        "google/vit-base-patch16-224",
        "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3",
    ),
    "vit-cifar10": (
        "aaraki/vit-base-patch16-224-in21k-finetuned-cifar10",
        "63acc43bab8617ad96b6a9cc35760802ba495fa1",
    ),
    "vit-cifar100": (
        "avanishd/vit-base-patch16-224-in21k-finetuned-cifar100",
        "1dc8766c25b7cd31b4bb90f1d2c9ae93f24a3e60",
    ),
    "sst2": (
        "textattack/bert-base-uncased-SST-2",
        "95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2",
    ),
    "qqp": (
        "textattack/bert-base-uncased-QQP",
        "226962dced5a914fa7d486b5f91307f2aee5f37e",
    ),
    "qnli": (
        "textattack/bert-base-uncased-QNLI",
        "a63ef5bad18761ededbc04fb8e0f0a2729b1508d",
    ),
    "mnli": (
        "textattack/bert-base-uncased-MNLI",
        "3a97f689528cbd91bcc71ab29ea6c20c089d8f28",
    ),
    "mrpc": (
        "textattack/bert-base-uncased-MRPC",
        "d421614df8fbeb22d6826a24d6397809fdc1e3ff",
    ),
    "stsb": (
        "textattack/bert-base-uncased-STS-B",
        "8a1d8f1cc0523b7af746daf104ddd0c1ce5911c1",
    ),
}


def fetch(root, repo, revision):
    api = HfApi(endpoint="https://huggingface.co")
    info = api.model_info(repo, revision=revision, files_metadata=True)
    files = {}
    weights = (
        "model.safetensors"
        if any(f.rfilename == "model.safetensors" for f in info.siblings)
        else "pytorch_model.bin"
    )
    for file in info.siblings:
        if (
            file.rfilename.endswith((".json", ".txt", ".md"))
            or file.rfilename == weights
        ):
            url = f"{api.endpoint}/{repo}/resolve/{info.sha}/{file.rfilename}"
            fetch_file(url, file, root / file.rfilename)
            files[file.rfilename] = dict(
                size=file.size, digest=file.lfs.sha256 if file.lfs else file.blob_id
            )
    (root / "source.json").write_text(
        json.dumps(dict(repository=repo, revision=info.sha, files=files), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument(
        "--models", choices=CHECKPOINTS, nargs="+", default=list(CHECKPOINTS)
    )
    a = p.parse_args()
    for key in a.models:
        fetch(a.output / key, *CHECKPOINTS[key])
