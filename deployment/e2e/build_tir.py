"""Compile the exact BERT best_ops records into standalone SM87 CUDA modules."""
import hashlib
import json
from pathlib import Path

import tvm
from tvm import tir
from tvm_ops.best_ops import load_a8w4
from tvm_ops.operators.fusion import projection_passes, split_mask_rows

TARGET = "cuda -arch=sm_87"
NAMES = ("maskgen", "pq", "uq", "pq_final")
OUT = Path("bin/tir")


@tvm.instrument.pass_instrument
class Launch:
    """Read the device argument permutation and static launch extents from TVM."""
    def __init__(self, symbol):
        self.symbol = symbol
        self.calls = []

    def run_after_pass(self, mod, info):
        if info.name != "tir.SplitHostDevice":
            return
        host = mod[self.symbol]
        order = {host.buffer_map[p].data: i for i, p in enumerate(host.params)}

        def collect(node):
            if not isinstance(node, tir.Call) or not isinstance(node.op, tvm.ir.GlobalVar):
                return
            dims = {}

            def extent(stmt):
                if isinstance(stmt, tir.AttrStmt) and stmt.attr_key == "thread_extent":
                    dims[stmt.node.thread_tag] = int(stmt.value)

            tir.stmt_functor.post_order_visit(mod[node.op].body, extent)
            axes = [f"{kind}.{axis}" for kind in ("blockIdx", "threadIdx") for axis in "xyz"]
            if not dims or set(dims) - set(axes):
                raise ValueError(dims)
            self.calls.append(dict(symbol=node.op.name_hint, dims=[dims.get(a, 1) for a in axes],
                                   order=[order[arg] for arg in node.args]))

        tir.stmt_functor.post_order_visit(host.body, collect)


def compile_one(k, name, func):
    symbol = f"aq_{name}_{k}"
    capture = Launch(symbol)
    if name.startswith("maskgen"):
        func = split_mask_rows(func)
    passes = projection_passes(name)
    with tvm.transform.PassContext(config={"tir.add_lower_pass": passes}, instruments=[capture]):
        lib = tvm.build(func.with_attr("global_symbol", symbol), target=TARGET, name=symbol)
    (device,) = lib.imported_modules
    (launch,) = capture.calls
    if sorted(launch["order"]) != list(range(len(launch["order"]))):
        raise ValueError(f"Unsupported device ABI for {symbol}")
    path = OUT / (symbol + ".cubin")
    device.save(str(path))
    launch.update(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return launch


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    records = {}
    for k in (768, 3072):
        shape = (128, k, 768, 8, 2, 16)
        funcs = load_a8w4(shape, TARGET, NAMES)
        if set(funcs) != set(NAMES):
            raise ValueError(f"Missing best_ops {set(NAMES)-set(funcs)} for {shape}. Run tvm_ops.operators.tune first.")
        directory = Path("tvm_ops/best_ops/a8w4/sm_87") / "_".join(map(str, shape))
        records[k] = {}
        aliases = {"maskgen_c2": "maskgen", "int8_mask": "maskgen", "int8_uq": "uq", "int8_final": "pq_final"}
        funcs.update({key: funcs[value] for key, value in aliases.items()})
        for name, func in funcs.items():
            item = compile_one(k, name, func)
            source = aliases.get(name, name)
            item["tir_sha256"] = hashlib.sha256((directory / f"{source}.tir.json").read_bytes()).hexdigest()
            records[k][name] = item
            print(k, name, item["symbol"], item["dims"], item["order"], flush=True)
    (OUT / "launch.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
