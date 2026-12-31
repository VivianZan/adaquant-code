"""Fetch torchvision's official ImageNet-1K reference weights with hash checking."""

import argparse
import hashlib
import json
from pathlib import Path
from torch.hub import download_url_to_file
from .vision import WEIGHTS


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    records = {}
    for arch in ("resnet18",):
        weights = WEIGHTS[arch]
        filename = weights.url.rsplit("/", 1)[-1]
        dest = a.output / filename
        prefix = dest.stem.rsplit("-", 1)[-1]
        if dest.exists():
            with dest.open("rb") as f:
                good = hashlib.file_digest(f, "sha256").hexdigest().startswith(prefix)
        else:
            good = False
        if not good:
            download_url_to_file(
                weights.url, str(dest), hash_prefix=prefix, progress=False
            )
        with dest.open("rb") as f:
            records[arch] = dict(
                url=weights.url,
                checkpoint=str(weights),
                sha256=hashlib.file_digest(f, "sha256").hexdigest(),
            )
    (a.output / "sources.json").write_text(json.dumps(records, indent=2))
