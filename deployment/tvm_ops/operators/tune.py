"""Tune INT8 C1/C2 kernels with TVM MetaSchedule on the local CUDA device."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import tvm
from tvm import meta_schedule as ms

from ..best_ops import load_a8w4
from .a8w4_gemm import default_operators, operators
from .a8w4_schedules import schedule_uq
from ..check import fixture, reference

NAMES = ("maskgen", "pq", "uq", "pq_final")
REGISTRY = Path(__file__).resolve().parents[1] / "best_ops"


def samples(shape, seed):
    data, weights, dist = fixture(shape, seed)
    limit = int(np.quantile(dist.min(2), .7))
    ids, sums, output = reference(shape, data, weights, dist, limit)
    full, _, final = reference(shape, data, weights, dist, 2**31 - 1)
    return {
        "maskgen": ([data["a"], data["heads"], np.array([limit], "int32")], ids),
        "pq": ([ids, data["lut"]], sums),
        "uq": ([ids, data["a"], data["packed"], sums, data["pq_ratio"], data["uq_ratio"]], output),
        "pq_final": ([full, data["lut"], data["pq_ratio"]], final),
    }


def allocate(device, args_info, repeat, inputs):
    _, dtype, shape = args_info[-1]
    return [[tvm.nd.array(x, device) for x in inputs] +
            [tvm.nd.empty(shape, dtype, device)] for _ in range(repeat)]


def evaluate(lib, device, config, batches, expected):
    from tvm.meta_schedule.runner.utils import run_evaluator_common

    for args in batches:
        lib(*args)
        np.testing.assert_array_equal(args[-1].numpy(), expected)
    return run_evaluator_common(lib, device, config, batches)


def tile(sch, name):
    row, col = sch.get_loops(sch.get_block(name))
    threads = sch.sample_categorical([32, 64, 128, 256], [.25] * 4)
    rows = sch.sample_categorical([1, 2, 4], [1 / 3] * 3)
    by, inner = sch.split(row, [None, rows])
    bx, lane = sch.split(col, [None, threads])
    sch.reorder(by, bx, lane, inner)
    sch.bind(sch.fuse(by, bx), "blockIdx.x")
    sch.bind(lane, "threadIdx.x")
    sch.unroll(inner)


def search(name, func, sample, target, work, opts):
    inputs, expected = sample
    schedule = partial(tile, name=name)
    if name == "uq" and len(inputs[2].shape) == 3:
        schedule = schedule_uq
    # TVM's FLOP visitor cannot traverse the string argument of DP4A externs.
    m, k, n, nc, tm, tk = opts.shape
    flops = {"maskgen": 3*m*k*nc, "uq": 2*m*k*n}.get(name, m*n*(k//tk))
    func = func.with_attr("estimated_flops", tvm.tir.IntImm("int64", flops))
    runner = ms.runner.LocalRunner(
        timeout_sec=60,
        evaluator_config=ms.runner.EvaluatorConfig(number=10, repeat=5, min_repeat_ms=1),
        f_alloc_argument=partial(allocate, inputs=inputs),
        f_run_evaluator=partial(evaluate, expected=expected),
    )
    db = ms.tune_tir(
        mod=func, target=target, work_dir=str(work), max_trials_global=opts.trials,
        num_trials_per_iter=min(16, opts.trials), num_tuning_cores=opts.workers, seed=42,
        builder=ms.builder.LocalBuilder(max_workers=opts.workers, timeout_sec=60),
        runner=runner, space=ms.space_generator.ScheduleFn(schedule),
        strategy="replay-trace", cost_model="random",
    )
    sch = ms.tir_integration.compile_tir(db, func, target)
    if sch is None:
        raise RuntimeError(f"No valid {name} schedule. Check {work}/logs")
    return sch.mod["main"]


def measure(func, sample, target, dev):
    inputs, expected = sample
    lib = tvm.build(func, target=target)
    args = [tvm.nd.array(x, dev) for x in inputs]
    out = tvm.nd.empty(expected.shape, str(expected.dtype), dev)
    lib(*args, out)
    np.testing.assert_array_equal(out.numpy(), expected)
    timer = lib.time_evaluator(lib.entry_name, dev, number=20, repeat=7)
    return float(np.median(timer(*args, out).results) * 1e6)


def threads(func):
    dims = {}

    def visit(node):
        if isinstance(node, tvm.tir.For) and node.thread_binding is not None:
            tag = node.thread_binding.thread_tag
            if tag.startswith("threadIdx."):
                dims[tag] = max(dims.get(tag, 1), int(node.extent))

    tvm.tir.stmt_functor.post_order_visit(func.body, visit)
    return int(np.prod(list(dims.values())))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shape", nargs=6, type=int, default=[32, 3072, 768, 8, 2, 16],
                   metavar=("M", "K", "N", "NC", "TM", "TK"))
    p.add_argument("--target", help="CUDA target matching device 0, inferred by default")
    p.add_argument("--kernels", nargs="+", choices=NAMES, default=NAMES)
    p.add_argument("--trials", type=int, default=32, help="budget per kernel")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--work-dir", type=Path, default=Path("results/tune"))
    p.add_argument("--output", type=Path, default=REGISTRY, help="best_ops root")
    opts = p.parse_args()
    shape = tuple(opts.shape)
    if opts.trials < 1 or opts.workers < 1 or shape[3] < 2:
        p.error("Require positive trials and workers and at least two centroids")
    dev = tvm.cuda(0)
    if not dev.exist:
        p.error("No local CUDA device")
    local = tvm.target.Target.from_device(dev)
    target = tvm.target.Target(opts.target) if opts.target else local
    if target.kind.name != "cuda" or target.arch != local.arch:
        p.error(f"Expected a local CUDA target with -arch={local.arch}")
    # MetaSchedule requires the physical thread and shared memory limits.
    attrs = dict(local.export())
    attrs.update(dict(target.export()))
    target = tvm.target.Target(attrs)
    funcs = operators(shape)
    defaults = default_operators(shape, target, opts.kernels)
    cases = samples(shape, 42)
    key = "_".join(map(str, shape))
    opts.work_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"{target.arch}_{key}_", dir=opts.work_dir)).resolve()
    print(f"Search logs: {work}", flush=True)
    dest = opts.output / "a8w4" / target.arch / key
    manifest = dest / "manifest.json"
    report = dict(interface="a8w4", shape=shape, target=str(target), kernels={})
    if manifest.exists():
        report = json.loads(manifest.read_text())
        defaults.update(load_a8w4(shape, target, opts.kernels, root=opts.output))
    validation = samples(shape, 43)
    updates = {}
    summary = {}
    for name in dict.fromkeys(opts.kernels):
        candidate = search(name, funcs[name], cases[name], target, work / name, opts)
        options = {"current": defaults[name], "metaschedule": candidate}
        times = {k: measure(f, cases[name], target, dev) for k, f in options.items()}
        winner = min(times, key=times.get)
        summary[name] = dict(median_us=times, winner=winner)
        (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"{name} median us {times}, winner={winner}", flush=True)
        if winner == "current" and name in report["kernels"]:
            continue
        func = options[winner]
        data = tvm.ir.save_json(func).encode()
        measure(tvm.ir.load_json(data.decode()), validation[name], target, dev)
        updates[name] = data
        report["kernels"][name] = dict(
            implementation=winner, threads_per_block=threads(func),
            tir_sha256=hashlib.sha256(data).hexdigest(), median_us=times,
            trials=opts.trials, device=dev.device_name, tvm_version=tvm.__version__,
        )
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        for name, data in updates.items():
            (Path(tmp) / f"{name}.tir.json").write_bytes(data)
        (Path(tmp) / manifest.name).write_text(json.dumps(report, indent=2) + "\n")
        for name in updates:
            path = Path(tmp) / f"{name}.tir.json"
            path.replace(dest / path.name)
        (Path(tmp) / manifest.name).replace(manifest)
    loaded = load_a8w4(shape, target, opts.kernels, root=opts.output)
    for name in opts.kernels:
        measure(loaded[name], validation[name], target, dev)
    print(f"Verified {', '.join(loaded)} in {dest}")


if __name__ == "__main__":
    main()
