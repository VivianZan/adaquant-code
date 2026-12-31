"""Fetch the labeled GLUE splits used by paper Table II; preserve upstream indices."""

import argparse
import json
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from .hub import fetch_file

TASKS = ("sst2", "qqp", "qnli", "mnli", "mrpc", "stsb")


def main(root, revision):
    api = HfApi(endpoint="https://huggingface.co")
    repo = "nyu-mll/glue"
    info = api.dataset_info(repo, revision=revision, files_metadata=True)
    manifest = {}
    for f in info.siblings:
        task, _, filename = f.rfilename.partition("/")
        if task not in TASKS or not filename.startswith(("train-", "validation")):
            continue
        path = fetch_file(
            f"{api.endpoint}/datasets/{repo}/resolve/{info.sha}/{f.rfilename}",
            f,
            root / f.rfilename,
        )
        pf = pq.ParquetFile(path)
        manifest[f.rfilename] = dict(
            rows=pf.metadata.num_rows, sha256=f.lfs.sha256, columns=pf.schema.names
        )
    (root / "sources.json").write_text(
        json.dumps(dict(repo=repo, revision=info.sha, files=manifest), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--revision", default="bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c")
    a = p.parse_args()
    main(a.output, a.revision)
