"""Package an AdaQuant BERT-base QNLI export for Jetson Orin."""

import argparse
import hashlib
import json
import shutil
import subprocess
import os
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile, BadZipFile

SOURCE = Path(__file__).resolve().parent
PROJECTIONS = {
    "attention.self.query": (768, 768),
    "attention.self.key": (768, 768),
    "attention.self.value": (768, 768),
    "attention.output.dense": (768, 768),
    "intermediate.dense": (768, 3072),
    "output.dense": (3072, 768),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def import_model(archive, target):
    names = archive.namelist()
    manifests = [n for n in names if n.split("/")[-1] == "layers.json"]
    if len(manifests) != 1 or len(names) != len(set(names)):
        raise ValueError("Expected a single layers.json and unique ZIP entries")
    prefix = manifests[0][: -len("layers.json")]
    checks = {}
    if prefix + "SHA256SUMS" in names:
        for line in archive.read(prefix + "SHA256SUMS").decode().splitlines():
            if line.strip():
                checksum, name = line.split(maxsplit=1)
                checks[name[2:] if name.startswith("./") else name] = checksum

    # Only write known data paths. Never extract or execute the export's scripts.
    def copy(name):
        if prefix + name not in names:
            raise ValueError(f"Missing {name}")
        path = target / name
        with archive.open(prefix + name) as src, path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if prefix + "SHA256SUMS" in names and checks.get(name) != digest(path):
            raise ValueError(f"Missing or invalid SHA256 for {name}")
        return path

    (target / "weights").mkdir(parents=True)
    cfg = json.loads(copy("config.json").read_text())
    layers = json.loads(copy("layers.json").read_text())
    expected = dict(
        num_hidden_layers=12,
        hidden_size=768,
        num_attention_heads=12,
        intermediate_size=3072,
        vocab_size=30522,
        max_position_embeddings=512,
        type_vocab_size=2,
        hidden_act="gelu",
        layer_norm_eps=1e-12,
    )
    if len(layers) != 72 or any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError("Expected BERT-base QNLI with 72 projections")
    for i in range(12):
        for suffix, dims in PROJECTIONS.items():
            key = f"bert.encoder.layer.{i}.{suffix}"
            spec = layers.get(key, {})
            modes = ("C0",) if suffix == "intermediate.dense" else ("C0", "C1", "C2")
            if (
                (spec.get("K"), spec.get("N")) != dims
                or spec.get("mode") not in modes
                or (spec["mode"] != "C0" and (spec.get("tm"), spec.get("tk")) != (2, 16))
            ):
                raise ValueError(f"Unsupported projection {key}: {spec}")
            copy(f"weights/{key}.npz")
    copy("other_weights.npz")
    copy("vocab.txt")
    for name in ("sample.npz", "validation.npz", "tokenizer.json"):
        if prefix + name in names:
            copy(name)


def convert(source, output, source_only=False):
    """Create a standalone AdaQuant + llama.cpp deployment directory."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "bundle"
        with ZipFile(source) as archive:
            import_model(archive, root / "model")
        for pattern in (
            "e2e/*.py",
            "tvm_ops/__init__.py",
            "tvm_ops/operators/__init__.py",
            "tvm_ops/operators/fusion.py",
            "tvm_ops/best_ops/__init__.py",
            "tvm_ops/best_ops/a8w4/sm_87/128_768_768_8_2_16/*.json",
            "tvm_ops/best_ops/a8w4/sm_87/128_3072_768_8_2_16/*.json",
            "e2e/*.cuh",
            "e2e/*.cpp",
            "README.md",
            "run.py",
            "run.sh",
            "build.sh",
        ):
            for path in SOURCE.glob(pattern):
                dst = root / path.relative_to(SOURCE)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dst)
        if not source_only:
            subprocess.run(
                ["bash", "build.sh"],
                cwd=root,
                check=True,
                env=dict(os.environ, PYTHON=sys.executable),
            )
        files = sorted(p for p in root.rglob("*") if p.is_file())
        (root / "SHA256SUMS").write_text(
            "".join(f"{digest(p)}  {p.relative_to(root).as_posix()}\n" for p in files)
        )
        root.rename(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="New directory for the device bundle")
    parser.add_argument("--source-only", action="store_true", help="Compile later on Orin")
    args = parser.parse_args()
    try:
        print(convert(args.zip, args.output or Path(args.zip.stem + "_orin"), args.source_only))
    except (BadZipFile, OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
