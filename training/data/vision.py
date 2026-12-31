"""Table III floating-point baselines using local CIFAR and ILSVRC2012 images."""

import argparse
import hashlib
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.transforms import InterpolationMode

CIFAR_STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
}
WEIGHTS = {
    "resnet18": models.ResNet18_Weights.IMAGENET1K_V1,
    "vit_b_16": models.ViT_B_16_Weights.IMAGENET1K_V1,
}


def load_float(arch, dataset, weights_dir, checkpoint=None):
    if arch == "vit_b_16":
        from transformers import ViTForImageClassification

        root = checkpoint or Path("models") / ("vit-" + dataset)
        net = ViTForImageClassification.from_pretrained(root, local_files_only=True)
        source = next(
            f
            for f in (root / "model.safetensors", root / "pytorch_model.bin")
            if f.exists()
        )
        return net.eval(), source
    classes = {"imagenet": 1000, "cifar10": 10, "cifar100": 100}[dataset]
    net = getattr(models, arch)(weights=None, num_classes=classes)
    if checkpoint is None:
        if dataset != "imagenet":
            checkpoint = Path("models") / dataset / arch / "best.pth"
        else:
            weights = WEIGHTS[arch]
            checkpoint = weights_dir / weights.url.rsplit("/", 1)[-1]
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return net.eval(), checkpoint


class ViTTransform:
    def __init__(self, root):
        from transformers import AutoImageProcessor

        self.processor = AutoImageProcessor.from_pretrained(
            root, local_files_only=True, use_fast=False
        )

    def __call__(self, image):
        return self.processor(images=image, return_tensors="pt")["pixel_values"][0]


def collate_images(rows):
    images, labels = zip(*rows)
    return torch.stack(images), torch.tensor(labels)


def vision_loader(data, batch_size, workers=0, **options):
    return DataLoader(
        data,
        batch_size=batch_size,
        collate_fn=collate_images,
        num_workers=workers,
        multiprocessing_context="spawn" if workers else None,
        **options,
    )


def dataset_for(task, arch, train=False, checkpoint=None):
    transform = None
    if arch == "vit_b_16":
        transform = ViTTransform(checkpoint or Path("models") / ("vit-" + task))
    if task == "imagenet":
        convert = transform or WEIGHTS[arch].transforms()
        data = datasets.ImageFolder(
            Path("data/imagenet") / ("train" if train else "val"), transform=convert
        )
        if train:
            for image in sorted(Path("data/imagenet-extra").glob("*/*.JPEG")):
                label = data.class_to_idx[image.parent.name]
                if not (Path(data.root) / image.parent.name / image.name).exists():
                    data.samples.append((str(image), label))
                    data.targets.append(label)
        return data
    cifar_root = Path("data/cifar")
    if arch == "vit_b_16":
        return (datasets.CIFAR10 if task == "cifar10" else datasets.CIFAR100)(
            cifar_root, train=train, transform=transform, download=False
        )
    mean, std = CIFAR_STATS[task]
    transform = transforms.Compose(
        [
            transforms.Resize(256, interpolation=InterpolationMode.BILINEAR),
            transforms.RandomCrop(224) if train else transforms.CenterCrop(224),
            *([transforms.RandomHorizontalFlip()] if train else []),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return (datasets.CIFAR10 if task == "cifar10" else datasets.CIFAR100)(
        cifar_root, train=train, transform=transform, download=False
    )


@torch.inference_mode()
def evaluate(model, loader, device):
    total = correct = top5 = 0
    for images, labels in loader:
        scores = model(images.to(device))
        if hasattr(scores, "logits"):
            scores = scores.logits
        ranked = scores.topk(5, dim=-1).indices.cpu()
        correct += (ranked[:, 0] == labels).sum().item()
        top5 += (ranked == labels[:, None]).any(1).sum().item()
        total += len(labels)
    return dict(images=total, correct=correct, top1=correct / total, top5=top5 / total)


def main(args):
    args.output.mkdir(exist_ok=True, parents=True)
    for task in args.datasets:
        model, source = load_float(args.arch, task, args.weights, args.checkpoint)
        loader = DataLoader(
            dataset_for(task, args.arch, checkpoint=args.checkpoint),
            batch_size=args.batch,
            shuffle=False,
            num_workers=0,
        )
        stats = evaluate(model.to(args.device), loader, args.device)
        with source.open("rb") as f:
            stats.update(
                checkpoint=str(source),
                sha256=hashlib.file_digest(f, "sha256").hexdigest(),
            )
        stats.update(arch=args.arch, dataset=task, device=args.device)
        (args.output / f"{args.arch}-{task}.json").write_text(
            json.dumps(stats, indent=2)
        )
        print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=list(WEIGHTS), required=True)
    p.add_argument(
        "--datasets",
        choices=["cifar10", "cifar100", "imagenet"],
        nargs="+",
        required=True,
    )
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--weights", type=Path, default=Path("models/torchvision"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--device", default="cpu")
    main(p.parse_args())
