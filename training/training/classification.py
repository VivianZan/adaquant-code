"""Shared calibration and single-GPU QAT for the paper's classifier workloads."""

import argparse
import filecmp
import json
import math
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ..data.glue import COLUMNS, dataset_order_logits, metrics
from ..data.glue_tokens import collate_tokens, load_cached
from ..data.vision import collate_images, dataset_for, load_float, vision_loader
from ..export import export_projection
from ..platforms import DEVICES, conv_pattern
from ..quant import HybridLinear, tiles
from ..quant.convolution import HybridConv2d, pack_nchw

from .allocation import next_batch
from .device import single_gpu

DEFAULT_R1_EPOCHS = 3
DEFAULT_R2_EPOCHS = 2
DEFAULT_R2_STEP = 4


def add_epoch_arguments(parser):
    parser.add_argument("--r1", type=int, help=f"initial QAT epochs (new run: {DEFAULT_R1_EPOCHS})")
    parser.add_argument("--r2", type=int, help=f"epochs per adjustment (new run: {DEFAULT_R2_EPOCHS})")


def resolve_epochs(args, saved):
    # Epoch counts also set the learning-rate and PQ temperature schedules.
    if args.r1 is None:
        args.r1 = saved.get("r1", DEFAULT_R1_EPOCHS)
    if args.r2 is None:
        args.r2 = saved.get("r2", DEFAULT_R2_EPOCHS)


class GlueRows(Dataset):
    def __init__(self, path):
        self.table = pq.read_table(path)

    def __len__(self):
        return self.table.num_rows

    def __getitem__(self, idx):
        return {
            c: self.table[c][int(idx)].as_py()
            for c in self.table.column_names
            if c != "idx"
        }


class Task:
    def __init__(self, args, device):
        self.task = args.task
        self.bert = args.task in COLUMNS
        self.device = device
        if self.bert:
            root = getattr(args, "checkpoint", None) or Path("models") / args.task
            self.model = AutoModelForSequenceClassification.from_pretrained(
                root, local_files_only=True
            )
            self.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
            folder = Path("data/glue") / args.task

            def rows(path):
                cached = load_cached(path, self.task, self.tokenizer)
                return cached if cached is not None else GlueRows(path)

            self.train_data = rows(next(folder.glob("train-*.parquet")))
            self.tests = {
                p.stem: rows(p) for p in sorted(folder.glob("validation*.parquet"))
            }
        else:
            self.model, _ = load_float(
                args.arch, args.task, Path("models/torchvision"), args.checkpoint
            )
            self.train_data = dataset_for(
                args.task, args.arch, train=True, checkpoint=args.checkpoint
            )
            self.tests = {
                "test": dataset_for(args.task, args.arch, checkpoint=args.checkpoint)
            }
        self.model.requires_grad_(False).eval().to(device)

    def collate(self, rows):
        if self.bert:
            if "input_ids" in rows[0]:
                return collate_tokens(rows, self.tokenizer)
            texts = [[r[c] for r in rows] for c in COLUMNS[self.task]]
            inputs = self.tokenizer(
                *texts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            return inputs, torch.tensor([r["label"] for r in rows])
        return collate_images(rows)

    def loader(self, data, batch_size, workers=0, **options):
        if self.bert:
            return DataLoader(data, batch_size=batch_size, collate_fn=self.collate, **options)
        return vision_loader(data, batch_size, workers, **options)

    def logits(self, inputs):
        if self.bert:
            return dataset_order_logits(
                self.task, self.model(**inputs.to(self.device)).logits
            )
        result = self.model(inputs.to(self.device))
        return result.logits if hasattr(result, "logits") else result

    @torch.inference_mode()
    def evaluate(self, loader):
        preds = []
        labels = []
        self.model.eval()
        for inputs, y in loader:
            logits = self.logits(inputs)
            pred = logits.flatten() if self.task == "stsb" else logits.argmax(-1)
            preds.extend(pred.cpu().tolist())
            labels.extend(y.tolist())
        return dict(samples=len(labels), **metrics(self.task, labels, preds))

    def loss(self, inputs, y):
        logits = self.logits(inputs)
        labels = y.to(self.device)
        if self.task == "stsb":
            return F.mse_loss(logits.flatten(), labels.float())
        return F.cross_entropy(logits, labels)


def replace(model, arch, platform="RTX4090"):
    projections = {}
    for name, mod in list(model.named_modules()):
        if (
            isinstance(mod, nn.Conv2d)
            and mod.kernel_size == (3, 3)
            and arch == "resnet18"
        ):
            converted = HybridConv2d(mod, conv_pattern(platform))
            model.set_submodule(name, converted)
            projections[name] = converted.projection
        elif (
            isinstance(mod, nn.Linear)
            and ".encoder.layer." in name
            and name.endswith((".query", ".key", ".value", ".dense"))
        ):
            converted = HybridLinear(mod, *DEVICES[platform][1:])
            model.set_submodule(name, converted)
            projections[name] = converted
    if not projections:
        raise ValueError("model does not expose supported classifier projections")
    return projections


@torch.no_grad()
def calibration_inputs(task, batches, modules, platform="RTX4090"):
    samples = {}
    peaks = {}
    hooks = []

    def observe(name, is_conv):
        def observe_input(mod, inputs):
            x = inputs[0]
            tm, tk = DEVICES[platform][1:]
            if is_conv:
                th, tw, ch = conv_pattern(platform)
                spatial = mod.tile if isinstance(mod, HybridConv2d) else (th, tw)
                x, _ = pack_nchw(x, mod, spatial)
                tm, tk = math.prod(spatial), ch * math.prod(mod.kernel_size)
            projection = mod.projection if isinstance(mod, HybridConv2d) else mod
            tm = getattr(projection, "tm", tm)
            tk = getattr(projection, "tk", tk)
            blocks = tiles(x, tm, tk).reshape(-1, tm * tk)
            idx = torch.randint(len(blocks), (64,), device=x.device)
            samples.setdefault(name, []).append(blocks[idx].float())
            peak = blocks.abs().max()
            peaks[name] = torch.maximum(peaks[name], peak) if name in peaks else peak

        return observe_input

    for name, (mod, is_conv) in modules.items():
        hooks.append(mod.register_forward_pre_hook(observe(name, is_conv)))
    try:
        for i, (inputs, _) in enumerate(batches):
            task.logits(inputs)
            if i == 7:
                break
    finally:
        for hook in hooks:
            hook.remove()
    return {name: torch.cat(parts) for name, parts in samples.items()}, peaks


@torch.no_grad()
def calibrate(task, loader, arch, platform="RTX4090"):
    modules = {}
    for name, mod in task.model.named_modules():
        conv = (
            isinstance(mod, nn.Conv2d)
            and mod.kernel_size == (3, 3)
            and arch == "resnet18"
        )
        linear = (
            isinstance(mod, nn.Linear)
            and ".encoder.layer." in name
            and name.endswith((".query", ".key", ".value", ".dense"))
        )
        if conv or linear:
            modules[name] = (mod, conv)
    samples, peaks = calibration_inputs(task, loader, modules, platform)
    layers = replace(task.model, arch, platform)
    sensitivity = {}
    for name, layer in layers.items():
        sensitivity[name] = layer.calibrate(samples[name])
        layer.log_a.copy_((peaks[name].clamp_min(1e-8) / 127).log())
    return layers, samples, sensitivity


def primary(task, scores):
    return scores["pearson"] if task == "stsb" else scores["accuracy"]


@torch.no_grad()
def fit_centers(layer, samples):
    # Calibration also estimates A8. Keep the observed or trained activation scale.
    scale = layer.direct_a if hasattr(layer, "direct_a") else layer.log_a
    saved = scale.clone()
    layer.calibrate(samples)
    scale.copy_(saved)


def select_initial(task, validation, layers, initial_samples, order, threshold, c2_first, log,
                   initial_c2_count=None):
    # Check a small set of sensitivity-ranked configurations on held-out training data.
    @torch.no_grad()
    def initial_allocation(count):
        full_pq = count if c2_first else count // 4
        for i, name in enumerate(order):
            layer = layers[name]
            rate = 1.0 if i < full_pq else (0.7 if i < count else 0.0)
            if rate != layer.rate:
                layer.rate = rate
                if rate:
                    # C2's training pool includes all tiles, while C1 fits
                    # its centers to the densest 70%. Preserve the observed A8 range.
                    fit_centers(layer, initial_samples[name])

    if initial_c2_count is not None:
        if not c2_first or not 0 <= initial_c2_count <= len(order):
            raise ValueError("initial C2 count must fit the sensitivity-ranked C2-first allocation")
        initial_allocation(initial_c2_count)
        log(dict(candidate_count=initial_c2_count, validation=task.evaluate(validation)))
        return initial_c2_count

    trials = []
    for count in sorted(
        {0, 1, max(1, len(order) // 8), max(1, len(order) // 4), len(order) // 2}
    ):
        initial_allocation(count)
        score = task.evaluate(validation)
        trials.append((primary(task.task, score), count))
        log(dict(candidate_count=count, validation=score))
    hybrid_trials = [pair for pair in trials if pair[1] > 0]
    feasible = [pair for pair in hybrid_trials if pair[0] >= threshold]
    count = (
        max(feasible, key=lambda p: p[1])[1] if feasible else max(hybrid_trials)[1]
    )
    initial_allocation(count)
    return count


def allocation_changes(order, rates, acceptable, expand_c2, step_size=DEFAULT_R2_STEP):
    """Replay the original policy for legacy classifier and QNLI checkpoints."""
    ranked = order if acceptable else reversed(order)
    endpoint = 1.0 if acceptable else 0.0
    choices = [n for n in ranked if rates[n] != endpoint][:step_size]
    if acceptable:
        return {n: 1.0 if expand_c2 or rates[n] > 0 else 0.7 for n in choices}
    return {n: 0.7 if rates[n] == 1.0 else 0.0 for n in choices}


def apply_changes(layers, samples, changes, *, fit_new=True):
    """Fit newly activated projections and keep trained centers on a C2 to C1 retry."""
    for name, rate in changes.items():
        layer = layers[name]
        was_uniform = layer.rate == 0
        layer.rate = rate
        if fit_new and was_uniform and rate:
            fit_centers(layer, samples[name])


def restore_trace(path, state):
    """Keep records committed alongside this classifier checkpoint."""
    end = state.get("trace_bytes")
    if end is None:
        # Old epoch checkpoints precede candidate validation. A stage checkpoint
        # includes that validation and a stage-entry checkpoint includes the last one.
        stage, epoch = state["stage"], state["epoch"]
        validated = state.get("validated_score") is not None
        end = 0
        with path.open("rb") as f:
            for line in f:
                row = json.loads(line)
                if "candidate_count" in row:
                    end = f.tell()
                    continue
                if not epoch and not stage and not validated:
                    break
                end = f.tell()
                if validated and row.get("candidate_stage") == stage:
                    break
                if not validated and epoch and (row.get("stage"), row.get("epoch")) == (stage, epoch):
                    break
                if not validated and not epoch and row.get("candidate_stage") == stage - 1:
                    break
            else:
                if epoch or stage or validated:
                    raise ValueError("classifier trace lacks the saved training boundary")
    with path.open("r+b") as f:
        length = f.seek(0, os.SEEK_END)
        if not 0 <= end <= length:
            raise ValueError("classifier trace is shorter than the saved checkpoint")
        if end != length:
            f.truncate(end)


def main(a):
    device = single_gpu()
    output = a.output
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.pt"
    trace = output / "trace.jsonl"
    if checkpoint.exists() and not a.resume:
        raise FileExistsError("choose another output directory or use --resume")
    if not checkpoint.exists() and trace.exists():
        with trace.open() as f:
            if any("candidate_count" not in json.loads(line) for line in f):
                raise FileExistsError("existing training trace has no checkpoint; choose a fresh output directory")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True) if a.resume else None
    prior_config = state["config"] if state is not None else {}
    resolve_epochs(a, prior_config)
    if a.rounds is None:
        a.rounds = prior_config.get("rounds")
    if a.rounds is not None and a.rounds < 0:
        raise ValueError("--rounds cannot be negative")
    # Never change the search policy partway through an existing training run.
    progressive = state is None or prior_config.get("r2_policy") == "progressive"
    platform = getattr(a, "tile_platform", None) or prior_config.get("tile_platform", "RTX4090")
    initial_c2_count = getattr(a, "initial_c2_count", None)
    if initial_c2_count is None:
        initial_c2_count = prior_config.get("initial_c2_count")
    c2_first = (
        progressive or initial_c2_count is not None
        or getattr(a, "c2_first", False) or prior_config.get("c2_first", False)
    )
    expand_c2 = prior_config.get("expand_c2", False)
    keep_samples = progressive or expand_c2
    if a.task not in COLUMNS and not a.arch:
        raise ValueError("vision tasks require --arch")
    workers = getattr(a, "vision_workers", 0)
    if workers < 0:
        raise ValueError("vision worker count must be nonnegative")
    # CIFAR ResNet random crop/flip draws from the main CPU RNG saved in the checkpoint.
    train_workers = workers if a.arch == "vit_b_16" or a.task == "imagenet" else 0
    task = Task(a, device)
    torch.manual_seed(a.seed)
    rng = torch.Generator().manual_seed(a.seed)
    permutation = torch.randperm(len(task.train_data), generator=rng)
    n_valid = min(512, max(32, len(permutation) // 50))
    training = Subset(task.train_data, permutation[n_valid:].tolist())
    # Reuse the same transformed held-out examples for every comparison.
    held = [task.train_data[i] for i in permutation[:n_valid].tolist()]
    validation = DataLoader(held, batch_size=a.micro, collate_fn=task.collate)
    loader = task.loader(
        training,
        batch_size=a.micro,
        workers=train_workers,
        shuffle=True,
        generator=rng,
    )
    baseline = task.evaluate(validation)
    float_validation = None
    if state is None and task.bert and a.checkpoint is not None:
        float_validation = {
            split: task.evaluate(task.loader(data, batch_size=a.micro))
            for split, data in task.tests.items()
        }
    calibration = [
        task.collate(
            [training[i] for i in range(start, min(start + a.micro, len(training)))]
        )
        for start in range(0, min(len(training), 8 * a.micro), a.micro)
    ]
    if state is not None and "order" in state:
        layers = replace(task.model, a.arch, platform)
        order = state["order"]
        if len(order) != len(layers) or set(order) != set(layers):
            raise ValueError("saved sensitivity ranking differs from the model projections")
        initial_samples = {n: v.to(device) for n, v in state.get("initial_samples", {}).items()}
        if keep_samples and initial_samples.keys() != layers.keys():
            raise ValueError("saved calibration tiles are incomplete")
    else:
        layers, initial_samples, sensitivity = calibrate(task, calibration, a.arch, platform)
        if state is not None:
            sensitivity = json.loads((output / "run.json").read_text())["sensitivity"]
        order = sorted(layers, key=sensitivity.get)
    effective = 128 if a.arch == "resnet18" else 64
    # Historical classifier checkpoints used one eighth of the projection count.
    legacy_step = state is not None and "r2_step" not in prior_config
    r2_step = max(1, len(order) // 8) if legacy_step else prior_config.get("r2_step", DEFAULT_R2_STEP)
    if effective % a.micro:
        raise ValueError("micro-batch must divide effective batch size")
    acc_steps = effective // a.micro
    lr = 1e-3 if a.arch == "resnet18" else 2e-5
    trainable = {n: v for n, v in task.model.named_parameters() if v.requires_grad}
    optimizer = (
        torch.optim.SGD(trainable.values(), lr=lr, momentum=0.9)
        if a.arch == "resnet18"
        else torch.optim.AdamW(trainable.values(), lr=lr)
    )
    config = dict(
        task=a.task,
        **({"tile_platform": platform} if platform != "RTX4090" else {}),
        **({"c2_first": True} if c2_first else {}),
        **({"initial_c2_count": initial_c2_count} if initial_c2_count is not None else {}),
        **({"expand_c2": True} if expand_c2 else {}),
        **({"r2_policy": "progressive"} if progressive else {}),
        arch=a.arch,
        seed=a.seed,
        r1=a.r1,
        r2=a.r2,
        **({} if legacy_step else {"r2_step": r2_step}),
        micro=a.micro,
        checkpoint=str(a.checkpoint),
        effective_batch=effective,
        learning_rate=lr,
        rounds=a.rounds,
        budget=a.budget,
    )

    def log(record):
        with (output / "trace.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")

    stage = epoch = step = 0
    changes = {}
    action = "initial"
    best = None
    validated_score = None
    threshold = primary(a.task, baseline) * (1 - a.budget)

    def candidate_rank(candidate):
        score, _, sum_rates = candidate
        return (score >= threshold, sum_rates if score >= threshold else 0, score)

    def snapshot(path):
        tmp = path.with_suffix(".tmp")
        torch.save(
            dict(
                config=config,
                params=trainable,
                optimizer=optimizer.state_dict(),
                rates={name: layer.rate for name, layer in layers.items()},
                thresholds={name: layer.gamma for name, layer in layers.items()},
                order=order,
                **({"initial_samples": initial_samples} if keep_samples else {}),
                **({"changes": changes, "action": action} if progressive else {}),
                stage=stage,
                epoch=epoch,
                step=step,
                best=best,
                validated_score=validated_score,
                trace_bytes=(output / "trace.jsonl").stat().st_size,
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
                sampler=rng.get_state(),
            ),
            tmp,
        )
        os.replace(tmp, path)

    def restore(state):
        if state["params"].keys() != trainable.keys() or state["rates"].keys() != layers.keys():
            raise ValueError("checkpoint projection or parameter names differ from classifier")
        if "thresholds" in state and state["thresholds"].keys() != layers.keys():
            raise ValueError("checkpoint routing thresholds are incomplete")
        with torch.no_grad():
            for name, value in state["params"].items():
                trainable[name].copy_(value)
            for name, value in state.get("thresholds", {}).items():
                layers[name].gamma.copy_(value)
        for name, rate in state["rates"].items():
            layers[name].rate = rate

    if state is not None:
        if state["config"] != config:
            raise ValueError("checkpoint configuration mismatch")
        validated_score = state.get("validated_score")
        if "validated_score" not in state and state["best"] is not None:
            # Historical stage snapshots were saved after validation. Ordinary
            # epoch checkpoints still have the previous stage's best candidate.
            stage_path = output / f"stage-{state['stage']:02d}.pt"
            if stage_path.is_file() and filecmp.cmp(checkpoint, stage_path, shallow=False):
                with (output / "trace.jsonl").open() as f:
                    validated_score = next(r["validation_score"] for r in map(json.loads, f)
                                           if r.get("candidate_stage") == state["stage"])
                state["validated_score"] = validated_score
        restore(state)
        optimizer.load_state_dict(state["optimizer"])
        stage, epoch, step, best = (
            state[k] for k in ("stage", "epoch", "step", "best")
        )
        if progressive:
            changes, action = state["changes"], state["action"]
            if bool(stage) != bool(changes) or any(
                state["rates"].get(name) != rate for name, rate in changes.items()
            ):
                raise ValueError("checkpoint R2 batch does not match its routes")
        if best is not None and len(best) == 2:
            prior = torch.load(
                output / f"stage-{best[1]:02d}.pt",
                map_location="cpu",
                weights_only=True,
            )
            best = (*best, sum(prior["rates"].values()))
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        rng.set_state(state["sampler"])
        restore_trace(output / "trace.jsonl", state)
        del state
    else:
        trials = []
        select_initial(task, validation, layers, initial_samples, order, threshold, c2_first,
                       trials.append, initial_c2_count)
        tmp = trace.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(row) + "\n" for row in trials))
        os.replace(tmp, trace)
        (output / "run.json").write_text(
            json.dumps(
                dict(
                    **config,
                    baseline=baseline,
                    **({"float_validation": float_validation} if float_validation is not None else {}),
                    sensitivity=sensitivity,
                    device=torch.cuda.get_device_name(),
                    gpu_uuid=str(torch.cuda.get_device_properties(device).uuid),
                    subset_validation=n_valid,
                    train_data_workers=train_workers,
                    test_data_workers=0 if task.bert else workers,
                ),
                indent=2,
            )
        )
        snapshot(checkpoint)
        if 0 in (getattr(a, "evaluation_step", None) or ()):
            snapshot(output / "evaluation-step-0.pt")
    if not keep_samples:
        initial_samples.clear()
    while True:
        epochs = a.r1 if stage == 0 else a.r2
        while epoch < epochs:
            task.model.eval()  # frozen batch-normalization and deterministic dropout
            for i, (inputs, labels) in enumerate(loader):
                fraction = (epoch + i / len(loader)) / epochs
                for layer in layers.values():
                    layer.temperature = 0.05**fraction
                optimizer.param_groups[0]["lr"] = (
                    lr * (1 + math.cos(math.pi * fraction)) / 2
                )
                if i % acc_steps == 0:
                    optimizer.zero_grad(set_to_none=True)
                    seen = 0
                loss = task.loss(inputs, labels)
                if not torch.isfinite(loss):
                    raise ArithmeticError("nonfinite task loss")
                (loss * len(labels)).backward()
                seen += len(labels)
                if (i + 1) % acc_steps == 0 or i + 1 == len(loader):
                    for p in trainable.values():
                        if p.grad is not None:
                            p.grad.div_(seen)
                    torch.nn.utils.clip_grad_norm_(
                        trainable.values(), 1.0, error_if_nonfinite=True
                    )
                    optimizer.step()
                    step += 1
                    if getattr(a, "evaluation_step", None) and (step == 1 or step % 128 == 0):
                        print(f"stage={stage} epoch={epoch + 1} step={step} loss={loss.item():.5f}", flush=True)
                    if step in (getattr(a, "evaluation_step", None) or ()):
                        # This mid-epoch snapshot stores quantizers for validation, without optimizer state.
                        target = output / f"evaluation-step-{step}.pt"
                        tmp = target.with_suffix(".tmp")
                        torch.save(dict(config=config, step=step, stage=stage,
                                        params=trainable, rates={n: layer.rate for n, layer in layers.items()}), tmp)
                        os.replace(tmp, target)
            epoch += 1
            log(
                dict(
                    stage=stage,
                    epoch=epoch,
                    step=step,
                    validation=task.evaluate(validation),
                    loss_last=loss.item(),
                )
            )
            snapshot(checkpoint)
        rates = {name: layer.rate for name, layer in layers.items()}
        if validated_score is None:
            validated_score = primary(a.task, task.evaluate(validation))
            candidate = (validated_score, stage, sum(rates.values()))
            if best is None or candidate_rank(candidate) > candidate_rank(best):
                best = candidate
            log(
                dict(
                    candidate_stage=stage,
                    validation_score=validated_score,
                    within_budget=validated_score >= threshold,
                    rates=rates,
                    **({"changes": changes, "action": action} if progressive else {}),
                )
            )
        snapshot(output / f"stage-{stage:02d}.pt")
        if a.rounds is not None and stage >= a.rounds:
            stop_reason = "max_r2_rounds"
            break
        acceptable = validated_score >= threshold
        if progressive:
            changes, action = next_batch(order, rates, changes, acceptable, r2_step)
        else:
            changes = allocation_changes(order, rates, acceptable, expand_c2, r2_step)
            action = "no_eligible_projections"
        if not changes:
            stop_reason = action
            break
        apply_changes(layers, initial_samples, changes, fit_new=keep_samples)
        stage += 1
        epoch = 0
        validated_score = None
        snapshot(checkpoint)
    modules = {
        name: (
            task.model.get_submodule(name),
            isinstance(task.model.get_submodule(name), HybridConv2d),
        )
        for name in layers
    }
    candidates = {}
    for line in (output / "trace.jsonl").read_text().splitlines():
        record = json.loads(line)
        if "candidate_stage" in record:
            candidates[record["candidate_stage"]] = record
    mixed = [s for s, r in candidates.items() if any(r["rates"].values())]
    hybrid_stage = (
        max(mixed, key=lambda s: candidates[s]["validation_score"]) if mixed else None
    )
    hybrid_folder = (
        None
        if hybrid_stage is None
        else ("." if hybrid_stage == best[1] else f"hybrid-stage-{hybrid_stage:02d}")
    )
    targets = {best[1]: output}
    if hybrid_stage is not None:
        targets[hybrid_stage] = output / hybrid_folder
    for index, folder in targets.items():
        folder.mkdir(parents=True, exist_ok=True)
        for layer in layers.values():
            layer.routing = "topk"
        restore(
            torch.load(
                output / f"stage-{index:02d}.pt", map_location="cpu", weights_only=True
            )
        )
        torch.manual_seed(a.seed)
        samples, _ = calibration_inputs(task, calibration, modules, platform)
        rates = {name: layer.rate for name, layer in layers.items()}
        for name, layer in layers.items():
            layer.update_threshold(samples[name])
            np.savez(folder / (name + ".npz"), **export_projection(modules[name][0], layer))
        (folder / "layers.json").write_text(json.dumps(rates, indent=2))
        for mode in ("a8w4", "topk", "threshold"):
            for name, layer in layers.items():
                layer.rate = 0.0 if mode == "a8w4" else rates[name]
                layer.routing = mode
            for split, data in task.tests.items():
                scores = task.evaluate(
                    task.loader(data, batch_size=a.micro, workers=workers)
                )
                log(dict(best_stage=index, mode=mode, split=split, metrics=scores))
    (output / "selection.json").write_text(
        json.dumps(
            dict(
                selected_stage=best[1],
                r2_rounds=stage,
                stop_reason=stop_reason,
                highest_validation_hybrid_stage=hybrid_stage,
                hybrid_export=hybrid_folder,
                validation_score=best[0],
                minimum_score=threshold,
                feasible=best[0] >= threshold,
                mean_projection_pq_rate=best[2] / len(layers),
            ),
            indent=2,
        )
    )


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--tile-platform", choices=DEVICES,
                   help="tile dimensions for calibration, QAT and export")
    p.add_argument("--c2-first", action="store_true", default=None,
                   help="start with C2 on the least sensitive projections (default for new runs)")
    p.add_argument("--initial-c2-count", type=int,
                   help="initialize this many lowest-sensitivity projections as C2, with all others C0")
    p.add_argument(
        "--task", required=True, choices=[*COLUMNS, "cifar10", "cifar100", "imagenet"]
    )
    p.add_argument("--arch", choices=["resnet18", "vit_b_16"])
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path, required=True)
    add_epoch_arguments(p)
    p.add_argument("--rounds", type=int,
                   help="maximum R2 rounds, including retries (default: stop on C1 failure or exhaustion)")
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--vision-workers", type=int, default=0, help="CPU decoding workers for deterministic vision splits")
    p.add_argument("--budget", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--evaluation-step", type=int, action="append",
                   help="save quantizer parameters for interim evaluation at this optimizer step (repeatable)")
    main(p.parse_args())


if __name__ == "__main__":
    cli()
