"""Check the signed A8/W4 GPU components and the two compiled Relax paths."""
import argparse
import json
from pathlib import Path

import numpy as np
import tvm
from tvm import relax
from .operators.a8w4_gemm import default_operators, graph, prepare_uq_weights
from .best_ops import load_a8w4
from .operators.a8w4_schedules import centroid_norms
GEMMS = {"A": (32, 3072, 768), "B": (8, 2048, 6144), "C": (32, 2048, 8192), "D": (128, 2048, 2048)}


def fixture(shape, seed, shared=False):
    m,k,n,nc,tm,tk = shape
    rng = np.random.default_rng(seed)
    groups = k//tk
    a = rng.integers(-128,128,(m,k),dtype=np.int8)
    w = rng.integers(-8,8,(n,k),dtype=np.int8)
    heads = rng.integers(-128,128,(groups,nc,tm,tk),dtype=np.int8)
    heads[:,1] = heads[:,0]  # Equal-distance centers must select the lowest ID.
    if shared:
        heads[:] = heads[0].copy()
    a[:tm,:tk] = heads[0,0]
    packed = ((w[:,::2].astype("uint8") & 15) | (w[:,1::2].astype("uint8") << 4))
    lut = np.empty((groups,nc,n,tm),dtype="int8")
    # Quantize the actual centroid x W4 products. Each channel's table has its own scale.
    lut_step = rng.integers(24,65,n,dtype=np.int32)
    for g in range(groups):
        block = w[:,g*tk:(g+1)*tk].astype("int32")
        dots = heads[g].astype("int32") @ block.T
        lut[g] = np.clip(np.rint(dots/lut_step),-128,127).transpose(0,2,1)
    uq_ratio = rng.uniform(.001,.012,n).astype("float32")
    data = dict(a=a,heads=heads,packed=prepare_uq_weights(packed,tk),lut=lut,uq_ratio=uq_ratio,
                pq_ratio=(lut_step*uq_ratio).astype("float32"))
    tiles = a.reshape(m//tm,tm,groups,tk).transpose(0,2,1,3)
    diff = tiles[:,:,None].astype("int32") - heads
    dist = np.sum(diff*diff,axis=(-2,-1),dtype="int64")
    return data,w,dist


def reference(shape, data, w, dist, limit):
    m,k,n,_,tm,tk = shape
    codes = dist.argmin(axis=2)
    ids = np.where(dist.min(axis=2)<=limit,codes,-1).astype("int8")
    partial = np.zeros((m,n),"int32")
    for i,row in enumerate(ids):
        take = np.flatnonzero(row>=0)
        partial[i*tm:(i+1)*tm] = data["lut"][take,row[take]].sum(axis=0,dtype="int32").T
    active = (ids<0).repeat(tm,axis=0).repeat(tk,axis=1)
    # FP64 BLAS represents every integer product and sum here exactly.
    dot = (data["a"]*active).astype("float64") @ w.astype("float64").T
    value = partial.astype("float32")*data["pq_ratio"] + dot.astype("float32")*data["uq_ratio"]
    return ids,partial,np.clip(np.rint(value),-128,127).astype("int8")


def check_shared(shape, seed, dev, target):
    data, weights, dist = fixture(shape, seed, shared=True)
    data["centers"] = data["heads"][0]
    data["norms"] = centroid_norms(data["centers"])
    args = {key:tvm.nd.array(value,dev) for key,value in data.items() if key != "heads"}
    checked = {}
    for route in ("C1","C2"):
        mod,keys = graph(shape,route,target=target,shared_codebook=True)
        vm = relax.VirtualMachine(relax.build(mod,target=target),dev)
        mask_key = "mask_shared_" + route.lower()
        mask_lib = tvm.build(default_operators(shape,target,[mask_key])[mask_key],target=target)
        # Test both sides of a nonzero inclusive cutoff as well as the zero-distance tie.
        boundary = int(dist.min(2).max())
        limits = ([-1, 0, boundary-1, boundary, int(np.quantile(dist.min(2),.7)), np.iinfo("int32").max]
                  if route == "C1" else [np.iinfo("int32").max])
        for limit in limits:
            args["cutoff"] = tvm.nd.array(np.array([limit],dtype="int32"),dev)
            ids,_,expected = reference(shape,data,weights,dist,limit)
            mask = tvm.nd.empty(ids.shape,"int8",dev)
            mask_lib(args["a"],args["centers"],args["norms"],args["cutoff"],mask)
            np.testing.assert_array_equal(mask.numpy(),ids)
            np.testing.assert_array_equal(vm["main"](*(args[k] for k in keys)).numpy(),expected)
        checked[route] = dict(cutoffs=list(map(int,limits)),verified_elements=len(limits)*expected.size)
    return checked


def check(shape, seed, dev, target):
    m,k,n,nc,tm,tk = shape
    data,w,dist = fixture(shape,seed)
    inputs = {key:tvm.nd.array(v,dev) for key,v in data.items()}
    ids = tvm.nd.empty((m//tm,k//tk),"int8",dev)
    partial = tvm.nd.empty((m,n),"int32",dev)
    final = tvm.nd.empty((m,n),"int8",dev)
    funcs = default_operators(shape, target)
    registered = load_a8w4(shape, target, (*funcs, "pq_route_c1", "pq_route_c2"))
    libs = {name:tvm.build(f,target=target) for name,f in funcs.items()}
    for name in ("maskgen","uq"):
        assert "__dp4a(" in libs[name].imported_modules[0].get_source()
    paths = {}
    for route in ("C1","C2"):
        mod,keys = graph(shape,route,target=target)
        for symbol in mod.get_global_vars():
            name = symbol.name_hint
            key = name
            if key not in registered:
                key = {"pq_route_c1": "pq", "pq_route_c2": "pq_final"}.get(name,name)
            if key in registered:
                tvm.ir.assert_structural_equal(
                    mod[symbol].without_attr("global_symbol"),
                    registered[key].without_attr("global_symbol"),
                    map_free_vars=True,
                )
        paths[route] = relax.VirtualMachine(relax.build(mod,target=target),dev),keys
    cases = {}
    for name,limit in (("all_uq",-1),("cutoff_tie",0),("mixed",int(np.quantile(dist.min(2),.7))),
                       ("all_pq",np.iinfo("int32").max)):
        inputs["cutoff"] = tvm.nd.array(np.array([limit],"int32"),dev)
        mask_ref,pq_ref,out_ref = reference(shape,data,w,dist,limit)
        libs["maskgen"](inputs["a"],inputs["heads"],inputs["cutoff"],ids)
        np.testing.assert_array_equal(ids.numpy(),mask_ref)
        libs["pq"](ids,inputs["lut"],partial)
        np.testing.assert_array_equal(partial.numpy(),pq_ref)
        # Standalone pq_final must skip negative IDs even though C2 never emits them.
        libs["pq_final"](ids,inputs["lut"],inputs["pq_ratio"],final)
        scaled = pq_ref.astype("float32") * data["pq_ratio"]
        np.testing.assert_array_equal(final.numpy(),np.clip(np.rint(scaled),-128,127).astype("int8"))
        libs["uq"](ids,inputs["a"],inputs["packed"],partial,inputs["pq_ratio"],inputs["uq_ratio"],final)
        np.testing.assert_array_equal(final.numpy(),out_ref)
        if name == "mixed":
            assert 0 < (mask_ref>=0).sum() < mask_ref.size and np.any(pq_ref)
        if name == "cutoff_tie":
            assert mask_ref[0,0] == 0
        routes = ["C1"]
        if name == "all_pq":
            routes.append("C2")
        for route in routes:
            vm,keys = paths[route]
            result = vm["main"](*(inputs[key] for key in keys)).numpy()
            assert result.shape == (m,n) and result.dtype == np.int8
            np.testing.assert_array_equal(result,out_ref)
        cases[name] = dict(pq_tiles=int((mask_ref>=0).sum()),tiles=mask_ref.size,
                           graph_outputs_verified=m*n*len(routes),routes=routes)
    # Isolate the output epilogue, including negative/positive ties and both endpoints.
    ties = np.resize(np.array([-301,-255,-5,-3,-1,1,3,5,253,255,301],"int32"),(m,n))
    ids.copyfrom(np.zeros(ids.shape,"int8"))
    partial.copyfrom(ties)
    half = tvm.nd.array(np.full(n,.5,"float32"),dev)
    expectation = np.clip(np.rint(ties*.5),-128,127).astype("int8")
    libs["uq"](ids,inputs["a"],inputs["packed"],partial,half,inputs["uq_ratio"],final)
    np.testing.assert_array_equal(final.numpy(),expectation)
    # Feed the same tie and saturation values through the fused C2 epilogue.
    per_col = np.resize(ties[0],n)
    edge_table = np.zeros_like(data["lut"])
    remaining = per_col.copy()
    for g in range(3):
        part = np.clip(remaining,-128,127)
        edge_table[g,0] = part[:,None]
        remaining -= part
    assert not np.any(remaining)
    libs["pq_final"](ids,tvm.nd.array(edge_table,dev),half,final)
    np.testing.assert_array_equal(final.numpy(),np.broadcast_to(expectation[0],(m,n)))
    result = dict(shape=list(shape),registered_kernels=sorted(registered),cases=cases,
                  rounding_and_saturation_checked=True)
    # Exercise generated shared-codebook schedules even without a registered kernel.
    result["shared_codebook"] = check_shared(shape,seed,dev,target)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases",nargs="+",choices=list("ABCD"),default=list("ABCD"))
    parser.add_argument("--patterns",nargs="+",choices=["2m16k","4m8k"],default=["2m16k","4m8k"])
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    dev = tvm.cuda()
    if not dev.exist:
        parser.error("requires a visible CUDA GPU")
    target = "cuda -arch=sm_"+dev.compute_version.replace(".","")
    rows = []
    for case in args.cases:
        for pat in args.patterns:
            tm,tk = {"2m16k":(2,16),"4m8k":(4,8)}[pat]
            rows.append(check((*GEMMS[case],8,tm,tk),42,dev,target))
            print(case,pat,"passed",flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(device=dev.device_name,target=target,seed=42,checks=rows),indent=2)+"\n")


if __name__ == "__main__":
    main()
