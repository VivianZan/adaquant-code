"""Download both CIFAR Python archives and verify the train and test batches."""

import argparse
import hashlib
import json
from pathlib import Path

from torchvision import datasets
from torchvision.datasets.utils import download_url


def main(root):
    root.mkdir(parents=True, exist_ok=True)
    report = {}
    for cls in (datasets.CIFAR10, datasets.CIFAR100):
        download_url(cls.url, root, cls.filename, cls.tgz_md5)
        train = cls(root, train=True, download=True)
        test = cls(root, train=False, download=False)
        archive = root / cls.filename
        with archive.open("rb") as f:
            archive_md5 = hashlib.file_digest(f, "md5").hexdigest()
        if archive_md5 != cls.tgz_md5:
            raise ValueError(f"archive checksum mismatch for {cls.__name__}")
        batches = {}
        for name, expected in cls.train_list + cls.test_list:
            with (root / cls.base_folder / name).open("rb") as f:
                digest = hashlib.file_digest(f, "md5").hexdigest()
            if digest != expected:
                raise ValueError(f"CIFAR batch checksum mismatch for {name}")
            batches[name] = digest
        report[cls.__name__] = dict(
            url=cls.url,
            archive=cls.filename,
            archive_md5=archive_md5,
            batches=batches,
            train=len(train),
            test=len(test),
            classes=len(train.classes),
        )
    tmp = root / "sources.tmp"
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(root / "sources.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, default=Path("data/cifar"), nargs="?")
    main(p.parse_args().root)
