"""CUDA GEMM with A8 inputs, packed signed W4 weights and symmetric A8 output."""
import numpy as np
from math import gcd
import tvm
from tvm import relax
from tvm.script import tir as T


def prepare_uq_weights(packed, tile_k, *, legacy=False):
    """Convert the export's two nibbles per byte to resident UQ weights, once."""
    packed = np.asarray(packed)
    if packed.ndim != 2 or packed.dtype != np.uint8:
        raise ValueError("Expected a uint8 [N,K/2] packed W4 export")
    if tile_k % 4 or tile_k <= 0 or (2 * packed.shape[1]) % tile_k:
        raise ValueError("Expected complete K tiles divisible by four")
    if tile_k % 8:
        return np.ascontiguousarray(packed)
    # Lane j holds W[j] in its low nibble and W[j+4] in its high nibble.
    n = packed.shape[0]
    groups = packed.reshape(n, -1, 4)
    words = np.zeros((groups.shape[1], n), dtype=np.uint32)
    for lane in range(4):
        shift = 4 * (lane % 2)
        low = (groups[:, :, lane // 2] >> shift) & 15
        high = (groups[:, :, 2 + lane // 2] >> shift) & 15
        words |= (low | (high << 4)).T.astype(np.uint32) << (8 * lane)
    if legacy or not _supports_tir_uq(packed.shape[1] * 2, tile_k):
        return words
    grouped = words.reshape(-1, tile_k // 8, n).transpose(0, 2, 1)
    return np.ascontiguousarray(grouped).view(np.int32)


def _supports_tir_uq(k, tk):
    return tk % 8 == 0 and k * 128 * 8 * 16 <= 2**31 - 1


def uq_weight_spec(n, k, tk, *, legacy=False):
    if not legacy and _supports_tir_uq(k, tk):
        return ((k // tk, n, tk // 8), "int32")
    return ((k // 8, n), "uint32") if tk % 8 == 0 else ((n, k // 2), "uint8")


def tir_uq(m, k, n, pm, pk, *, fused):
    """Build the ballot/DP4A UQ core with either a dot-only or a fused C1 store."""
    if min(m, k, n, pm, pk) <= 0 or m % pm or k % pk or pk % 8:
        raise ValueError("Require positive dimensions, PM dividing M, PK dividing K and PK divisible by 8")
    if k * 128 * 8 * 16 > 2**31 - 1:
        raise ValueError("Scaled signed DP4A accumulation could exceed int32")
    rows, groups, words = m // pm, k // pk, pk // 8
    tiles = (n + 31) // 32
    symbol = f"GEMM_Mix_A8W4_M{m}_N{n}_K{k}_{pm}m{pk}k"

    @T.macro
    def accumulate(mask, a, w, sums):
        bits = T.alloc_buffer((rows, (groups + 31) // 32, 32), "uint32")
        # The schedule maps z to the lane. Even lanes past N must join the ballot.
        for i, g, lane in T.grid(rows, (groups + 31) // 32, 32):
            with T.block("ballot"):
                r, b, z = T.axis.remap("SSS", [i, g, lane])
                enabled = T.if_then_else(b*32+z < groups, mask[r, b*32+z] == -1, T.bool(False))
                bits[r, b, z] = T.call_pure_extern(
                    "uint32", "__ballot_sync", T.uint32(0xffffffff), T.Cast("int32", enabled))

        for i, j, lane, g in T.grid(rows, tiles, 32, groups):
            with T.block("gemm"):
                r, c, z, b = T.axis.remap("SSSR", [i, j, lane, g])
                with T.init():
                    for p in T.unroll(pm):
                        sums[r*pm+p, c, z] = 0
                active = bits[r, b//32, z] & (T.uint32(1) << T.Cast("uint32", b % 32))
                if c*32+z < n and active != T.uint32(0):
                    for q in T.unroll(words):
                        word = T.reinterpret("uint32", w[b, c*32+z, q])
                        for h in T.unroll(2):
                            # A nibble in the high half of a byte represents signed 16*W.
                            v = T.reinterpret("int32", (word << T.uint32(4-4*h)) & T.uint32(0xf0f0f0f0))
                            for p in T.unroll(pm):
                                off = b*pk + q*8 + h*4
                                x = T.reinterpret("int32", a[r*pm+p, off:off+4])
                                sums[r*pm+p, c, z] = T.call_pure_extern(
                                    "int32", "__dp4a", x, v, sums[r*pm+p, c, z])


    @T.prim_func
    def dot(mask: T.Buffer((rows, groups), "int8"), a: T.Buffer((m, k), "int8"),
             w: T.Buffer((groups, n, words), "int32"), out: T.Buffer((m, n), "int32")):
        # The FLOP visitor cannot traverse call_pure_extern string arguments.
        # Report dense-equivalent operations; ranking uses measured GPU time.
        T.func_attr({"global_symbol": symbol, "tir.noalias": True,
                     "estimated_flops": T.int64(2*m*k*n)})
        sums = T.alloc_buffer((m, tiles, 32), "int32")
        accumulate(mask, a, w, sums)
        for i, j, lane in T.grid(m, tiles, 32):
            with T.block("store"):
                r, c, z = T.axis.remap("SSS", [i, j, lane])
                if c*32+z < n:
                    out[r, c*32+z] = sums[r, c, z] >> 4

    @T.prim_func
    def uq(mask: T.Buffer((rows, groups), "int8"), a: T.Buffer((m, k), "int8"),
           w: T.Buffer((groups, n, words), "int32"), partial: T.Buffer((m, n), "int32"),
           pq_ratio: T.Buffer((n,), "float32"), uq_ratio: T.Buffer((n,), "float32"),
           out: T.Buffer((m, n), "int8")):
        T.func_attr({"tir.noalias": True, "estimated_flops": T.int64(2*m*k*n)})
        sums = T.alloc_buffer((m, tiles, 32), "int32")
        accumulate(mask, a, w, sums)
        for i, j, lane in T.grid(m, tiles, 32):
            with T.block("store"):
                r, c, z = T.axis.remap("SSS", [i, j, lane])
                if c*32+z < n:
                    col = c*32+z
                    pv = T.call_pure_extern("float32", "__fmul_rn", T.Cast("float32", partial[r,col]), pq_ratio[col])
                    uv = T.call_pure_extern("float32", "__fmul_rn", T.Cast("float32", sums[r,c,z] >> 4), uq_ratio[col])
                    out[r,col] = T.Cast("int8", T.nearbyint(T.max(-128.0, T.min(127.0, pv + uv))))

    return uq if fused else dot


def _tiled_maskgen(shape, threads):
    """Evaluate several M tiles per thread with the same per-group centers."""
    m, k, _, nc, tm, tk = shape
    rows, groups = m // tm, k // tk
    if tk not in (8, 16) or tm * tk != 32 or nc != 8 or threads < 32:
        return None
    # Leave enough warps for small projections. Adjacent lanes reuse heads
    # for the same K group while each thread keeps its M tiles in registers.
    items = gcd(rows, 4) if rows * groups >= 1024 else 1
    cols = gcd(groups, 4 if rows >= 32 else 2)
    work = rows * groups // items
    if work % 32:
        return None
    words = tk // 4
    vector = "int32x" + str(words)

    @T.prim_func
    def maskgen(a: T.Buffer((m, k), "int8"), heads: T.Buffer((groups, nc, tm, tk), "int8"),
                cutoff: T.Buffer((1,), "int32"), mask: T.Buffer((rows, groups), "int8")):
        T.func_attr({"tir.noalias": True})
        x = T.alloc_buffer((items, tm, words), "int32", scope="local")
        y = T.alloc_buffer((tm, words), "int32", scope="local")
        xx = T.alloc_buffer((items,), "int32", scope="local")
        yy = T.alloc_buffer((1,), "int32", scope="local")
        dot = T.alloc_buffer((1,), "int32", scope="local")
        best = T.alloc_buffer((items,), "int32", scope="local")
        for block in T.thread_binding(work // 32, thread="blockIdx.x"):
            for lane in T.thread_binding(32, thread="threadIdx.x"):
                v = block * 32 + lane
                row = v // cols % (rows // items) * items
                g = v // (cols * (rows // items)) * cols + v % cols
                for i in T.unroll(items):
                    xx[i] = 0
                    best[i] = T.max_value("int32")
                    for r in T.unroll(tm):
                        x[i, r, 0:words] = T.reinterpret(vector, a[(row+i)*tm+r, g*tk:g*tk+tk])
                        for q in T.unroll(words):
                            xx[i] = T.call_pure_extern("int32", "__dp4a", x[i,r,q], x[i,r,q], xx[i])
                for c in T.unroll(nc):
                    yy[0] = 0
                    for r in T.unroll(tm):
                        y[r, 0:words] = T.reinterpret(vector, heads[g, c, r, 0:tk])
                        for q in T.unroll(words):
                            yy[0] = T.call_pure_extern("int32", "__dp4a", y[r,q], y[r,q], yy[0])
                    for i in T.unroll(items):
                        dot[0] = 0
                        for r in T.unroll(tm):
                            for q in T.unroll(words):
                                dot[0] = T.call_pure_extern("int32", "__dp4a", x[i,r,q], y[r,q], dot[0])
                        # The common x norm can wait until after argmin. Three
                        # low bits break ties by center ID, even for negative scores.
                        score = yy[0] - 2 * dot[0]
                        best[i] = T.min(best[i], score * 8 + c)
                for i in T.unroll(items):
                    distance = xx[i] + (best[i] >> 3)
                    mask[row+i,g] = T.if_then_else(
                        distance <= cutoff[0], T.Cast("int8", best[i] & 7), T.int8(-1))

    return maskgen


def _vector_pq(shape, threads, *, final, all_pq=False, tuning=None):
    """Return a CUDA lookup kernel, or None if the tiles need the scalar schedule.

    One LUT word spans two adjacent columns for tm=2, or one column for
    tm=4. The view aliases the exported table, so there is no packing pass.
    Only the all-PQ graph guarantees that every mask byte is a valid index.
    """
    m, k, n, nc, tm, tk = shape
    rows, groups = m // tm, k // tk
    if tm not in (1, 2, 4) or groups % 4 or threads < 32:
        return None
    vec = 4 // tm
    if n % (32 * vec):
        return None

    # For small outputs two half-warps reduce independent halves of K.
    # Larger projections have enough column parallelism without a shuffle.
    parts = 2 if m * n <= 32768 and groups % 8 == 0 else 1
    lanes = 32 // parts
    warps = min(4, threads // 32)
    if tuning is not None:
        warps, tuned_items, tuned_unroll = tuning
    row_tiles = gcd(rows, warps)
    # Each lane reuses one mask ID across several independent LUT words.
    # Keep the C2 lane workload unchanged when requantization runs separately.
    items = 4 if not final and not all_pq and m * n >= 131072 else 2
    items = gcd(tuned_items if tuning else items, n // (vec * lanes))
    # With four words per ID the warp can profitably skip the whole update.
    # Shorter updates use predicated loads and skip only all-UQ mask words.
    skip_code = items == 4
    col_warps = gcd(warps // row_tiles, n // (vec * lanes * items))
    width = col_warps * lanes
    blocks = n // (width * items * vec)
    unroll = gcd(tuned_unroll if tuning else 8, groups // parts)

    @T.macro
    def store_partial(output, scale, r, c, value):
        output[r, c] = value

    @T.macro
    def store_final(output, scale, r, c, value):
        scaled = T.Cast("float32", value) * scale[c]
        output[r, c] = T.Cast("int8", T.nearbyint(T.max(-128.0, T.min(127.0, scaled))))

    store = store_final if final else store_partial

    @T.macro
    def lookup(mask, lut, scale, output):
        acc = T.alloc_buffer((items, 4), "int32", scope="local")
        flat = T.decl_buffer((groups, nc, n // vec, 4), "int8", data=lut.data)
        for block in T.thread_binding(blocks * (rows // row_tiles), thread="blockIdx.x"):
            for tx in T.thread_binding(32 * col_warps * row_tiles, thread="threadIdx.x"):
                # Adjacent blocks cover the same columns to reuse cached LUT entries.
                row = block % (rows // row_tiles) * row_tiles + tx // (32 * col_warps)
                tile = block // (rows // row_tiles)
                col = tile * width * items + (tx // 32) % col_warps * lanes + tx % lanes
                part = (tx % 32) // lanes
                for i in T.unroll(items):
                    for r in T.unroll(4):
                        acc[i, r] = 0
                for outer in T.serial(groups // (parts * unroll)):
                    for q in T.unroll(unroll // 4):
                        start = part * (groups // parts) + outer * unroll + q * 4
                        codes = T.reinterpret("int32", mask[row, start:start + 4])
                        if all_pq or skip_code or codes != -1:
                            for j in T.unroll(4):
                                code = T.Cast("int32", T.Cast("int8", codes >> (8 * j)))
                                if not skip_code or code >= 0:
                                    for i in T.unroll(items):
                                        # Lazy selection keeps negative IDs out of the LUT.
                                        word = T.if_then_else(
                                            all_pq or skip_code or code >= 0,
                                            T.reinterpret("uint32", flat[start + j, code, col + i * width, 0:4]),
                                            T.uint32(0))
                                        for r in T.unroll(4):
                                            byte = T.Cast("int8", word >> T.uint32(8 * r))
                                            acc[i, r] += T.Cast("int32", byte)
                if parts == 2:
                    for i in T.unroll(items):
                        for r in T.unroll(4):
                            acc[i, r] += T.tvm_warp_shuffle_down(
                                T.uint32(0xffffffff), acc[i, r], 16, 32, 32)
                if part == 0:
                    for i in T.unroll(items):
                        for r in T.unroll(4):
                            out_col = (col + i * width) * vec + r // tm
                            store(output, scale, row * tm + r % tm, out_col, acc[i, r])

    if not final:
        @T.prim_func
        def pq(mask: T.Buffer((rows, groups), "int8"), lut: T.Buffer((groups, nc, n, tm), "int8"),
               partial: T.Buffer((m, n), "int32")):
            T.func_attr({"tir.noalias": True})
            lookup(mask, lut, None, partial)
        return pq

    @T.prim_func
    def pq_final(mask: T.Buffer((rows, groups), "int8"), lut: T.Buffer((groups, nc, n, tm), "int8"),
                 pq_ratio: T.Buffer((n,), "float32"), out: T.Buffer((m, n), "int8")):
        T.func_attr({"tir.noalias": True})
        lookup(mask, lut, pq_ratio, out)

    return pq_final


def operators(shape):
    m, k, n, nc, tm, tk = shape
    if min(shape) <= 0 or m % tm or k % tk or tk % 4 or nc > 128:
        raise ValueError("Expected complete tiles, a K tile divisible by four and at most 128 centers")
    if tm * tk * 255**2 > 2**31-1 or k * 128 * 8 > 2**31-1:
        raise ValueError("Distances or dot products can exceed int32")
    rows, groups = m // tm, k // tk

    @T.prim_func
    def maskgen(a: T.Buffer((m,k), "int8"), heads: T.Buffer((groups,nc,tm,tk), "int8"),
                cutoff: T.Buffer((1,), "int32"), mask: T.Buffer((rows,groups), "int8")):
        for i, g in T.grid(rows, groups):
            with T.block("maskgen"):
                vi, vg = T.axis.remap("SS", [i, g])
                best = T.alloc_buffer((1,), "int32", scope="local")
                idx = T.alloc_buffer((1,), "int8", scope="local")
                dist = T.alloc_buffer((1,), "int32", scope="local")
                best[0] = T.max_value("int32")
                idx[0] = T.int8(-1)
                for c in range(nc):
                    dist[0] = 0
                    for r, q in T.grid(tm, tk//4):
                        h = vg*tk + 4*q
                        x = T.reinterpret("int32", a[vi*tm+r,h:h+4])
                        y = T.reinterpret("int32", heads[vg,c,r,4*q:4*q+4])
                        xx = T.call_pure_extern("int32", "__dp4a", x, x, 0)
                        yy = T.call_pure_extern("int32", "__dp4a", y, y, 0)
                        xy = T.call_pure_extern("int32", "__dp4a", x, y, 0)
                        dist[0] += xx + yy - 2*xy
                    if dist[0] < best[0]:
                        best[0] = dist[0]
                        idx[0] = T.Cast("int8", c)
                mask[vi,vg] = T.if_then_else(best[0] <= cutoff[0], idx[0], T.int8(-1))

    @T.macro
    def lut_sum(mask, lut, row, col, acc):
        acc[0] = 0
        for g in T.serial(groups):
            code = T.Cast("int32", mask[row//tm,g])
            if code >= 0:
                acc[0] += T.Cast("int32", lut[g,code,col,row%tm])

    @T.macro
    def requant(value, out, row, col):
        out[row,col] = T.Cast("int8", T.nearbyint(T.max(-128.0, T.min(127.0, value))))

    @T.prim_func
    def pq(mask: T.Buffer((rows,groups),"int8"), lut: T.Buffer((groups,nc,n,tm),"int8"),
           partial: T.Buffer((m,n),"int32")):
        for i,j in T.grid(m,n):
            with T.block("pq"):
                r,c = T.axis.remap("SS",[i,j])
                acc = T.alloc_buffer((1,),"int32",scope="local")
                lut_sum(mask,lut,r,c,acc)
                partial[r,c] = acc[0]

    @T.prim_func
    def pq_final(mask: T.Buffer((rows,groups),"int8"), lut: T.Buffer((groups,nc,n,tm),"int8"),
                 pq_ratio: T.Buffer((n,),"float32"), out: T.Buffer((m,n),"int8")):
        for i,j in T.grid(m,n):
            with T.block("pq_final"):
                r,c = T.axis.remap("SS",[i,j])
                acc = T.alloc_buffer((1,),"int32",scope="local")
                lut_sum(mask,lut,r,c,acc)
                requant(T.Cast("float32",acc[0])*pq_ratio[c],out,r,c)

    weight_shape, weight_dtype = uq_weight_spec(n, k, tk, legacy=True)

    @T.prim_func
    def uq(mask: T.Buffer((rows,groups),"int8"), a: T.Buffer((m,k),"int8"),
           w: T.Buffer(weight_shape,weight_dtype), partial: T.Buffer((m,n),"int32"),
           pq_ratio: T.Buffer((n,),"float32"), uq_ratio: T.Buffer((n,),"float32"),
           out: T.Buffer((m,n),"int8")):
        for i,j in T.grid(m,n):
            with T.block("uq"):
                r,c = T.axis.remap("SS",[i,j])
                T.reads(mask[r//tm, 0:groups], a[r, 0:k], w[0:weight_shape[0], 0:weight_shape[1]],
                        partial[r,c], pq_ratio[c], uq_ratio[c])
                T.writes(out[r,c])
                dot = T.alloc_buffer((1,),"int32",scope="local")
                word = T.alloc_buffer((1,),"uint32",scope="local")
                dot[0] = 0
                for g in T.serial(groups):
                    if mask[r//tm,g] == -1:
                        if tk % 8 == 0:
                            for q in T.unroll(tk // 8):
                                off = g * tk + q * 8
                                weight = w[off // 8, c]
                                for half in T.unroll(2):
                                    start = off + half * 4
                                    x = T.reinterpret("int32", a[r, start:start + 4])
                                    nib = (weight >> T.uint32(half * 4)) & T.uint32(0x0f0f0f0f)
                                    sign = T.uint32(0x08080808)
                                    lanes = T.call_pure_extern("uint32", "__vsub4", nib ^ sign, sign)
                                    dot[0] = T.call_pure_extern(
                                        "int32", "__dp4a", x, T.reinterpret("int32", lanes), dot[0])
                        else:
                            for q in range(tk//4):
                                h = g*tk + 4*q
                                x = T.reinterpret("int32",a[r,h:h+4])
                                word[0] = T.uint32(0)
                                for lane in T.unroll(4):
                                    nibble = (T.Cast("int32",w[c,(h+lane)//2]) >> (4*(lane%2))) & 15
                                    signed = (nibble ^ 8) - 8
                                    word[0] = word[0] | (T.Cast("uint32",signed & 255) << (8*lane))
                                dot[0] = T.call_pure_extern("int32","__dp4a",x,T.reinterpret("int32",word[0]),dot[0])
                # Ratios are LUT scale / output scale and (A scale * W scale) / output scale.
                pv = T.call_pure_extern("float32","__fmul_rn",T.Cast("float32",partial[r,c]),pq_ratio[c])
                uv = T.call_pure_extern("float32","__fmul_rn",T.Cast("float32",dot[0]),uq_ratio[c])
                requant(pv + uv,out,r,c)

    current_uq = tir_uq(m, k, n, tm, tk, fused=True) if _supports_tir_uq(k, tk) else uq
    return dict(maskgen=maskgen, pq=pq, uq=current_uq, uq_legacy=uq, pq_final=pq_final)


def scheduled(func, name, threads=128):
    sch = tvm.tir.Schedule(func)
    if name == "uq" and len(func.buffer_map[func.params[2]].shape) == 3:
        # Tiled W4 uses the ballot workload; the legacy UQ has a 2-D weight buffer.
        from .a8w4_schedules import schedule_uq
        schedule_uq(sch, (min(8, threads // 32), 3, 32))
        return sch.mod["main"]
    loops = sch.get_loops(sch.get_block(name))
    outer, inner = sch.split(sch.fuse(*loops), factors=[None, threads])
    sch.bind(outer, "blockIdx.x")
    sch.bind(inner, "threadIdx.x")
    return sch.mod["main"]


def default_operators(shape, target=None, names=None):
    """Prefer measured kernels, then shape-specific schedules and the scalar fallback."""
    from ..best_ops import cuda_thread_limit, load_a8w4

    if target is None:
        target = tvm.target.Target.current()
    if target is None and tvm.cuda().exist:
        target = "cuda -arch=sm_" + tvm.cuda().compute_version.replace(".", "")
    if target is not None:
        target = tvm.target.Target(target)
        if target.kind.name != "cuda":
            raise ValueError("A8W4 GEMM requires a CUDA target")
    names = ("maskgen", "pq", "uq", "pq_final") if names is None else tuple(names)
    fallback = {"pq_route_c1": "pq", "pq_route_c2": "pq_final"}
    lookup = set(names) | {fallback[n] for n in names if n in fallback}
    saved = load_a8w4(shape, target, lookup) if target is not None else {}
    funcs = {}
    generic = None
    threads = min(128, cuda_thread_limit(target)) if target is not None else 128
    for name in names:
        base = fallback.get(name, name)
        if name in saved or base in saved:
            funcs[name] = saved[name] if name in saved else saved[base]
        elif name in ("mask_shared_c1", "mask_shared_c2"):
            from .a8w4_schedules import mma_shared_mask, shared_mask
            m, k, _, _, tm, tk = shape
            if generic is None:
                generic = operators(shape)  # Validate geometry and accumulator bounds.
            mixed = name == "mask_shared_c1"
            arch = str(target.arch)[3:] if target is not None else ""
            fast = mma_shared_mask(shape, mixed, threads) if arch.isdigit() and int(arch) >= 80 else None
            funcs[name] = fast if fast is not None else shared_mask(
                shape, mixed, gcd(threads, (m // tm) * (k // tk)), 1)
        else:
            if generic is None:
                generic = operators(shape)
            if base == "maskgen":
                fast = _tiled_maskgen(shape, threads)
                if fast is not None:
                    funcs[name] = fast
                    continue
            if base in ("pq", "pq_final"):
                fast = _vector_pq(shape, threads, final=base == "pq_final", all_pq=name == "pq_route_c2")
                if fast is not None:
                    funcs[name] = fast
                    continue
            limit = threads
            if base == "uq" and _supports_tir_uq(shape[1], shape[5]):
                limit = min(256, cuda_thread_limit(target)) if target is not None else 256
            funcs[name] = scheduled(generic[base], "uq" if base == "uq_legacy" else base, limit)
    return funcs


def graph(shape, route, funcs=None, *, target=None, shared_codebook=False):
    """Build a signed A8/W4 projection with an inclusive C1 cutoff or all-PQ C2.

    Shared-codebook callers supply centers and their precomputed squared norms.
    The default input ABI accepts separate heads for every reduction tile.
    """
    if route not in ("C1","C2"):
        raise ValueError("Expected C1 or C2")
    mask_name = "mask_shared_" + route.lower() if shared_codebook else "maskgen"
    pq_name = "pq" if route == "C1" else "pq_final"
    if not funcs:
        pq_name = "pq_route_" + route.lower()
        names = (mask_name, pq_name, "uq") if route == "C1" else (mask_name, pq_name)
        funcs = default_operators(shape, target, names)
    elif shared_codebook and "pq_route_" + route.lower() in funcs:
        pq_name = "pq_route_" + route.lower()
    m,k,n,nc,tm,tk = shape
    specs = dict(a=((m,k),"int8"))
    if shared_codebook:
        specs.update(centers=((nc,tm,tk),"int8"), norms=((nc,),"int32"))
    else:
        specs["heads"] = ((k//tk,nc,tm,tk),"int8")
    specs.update(lut=((k//tk,nc,n,tm),"int8"), pq_ratio=((n,),"float32"))
    if route == "C1":
        weight = funcs["uq"].buffer_map[funcs["uq"].params[2]]
        specs.update(cutoff=((1,),"int32"), packed=(weight.shape, weight.dtype), uq_ratio=((n,),"float32"))
    args = {key:relax.Var(key,relax.TensorStructInfo(*spec)) for key,spec in specs.items()}
    bb = relax.BlockBuilder()
    def call(name, params, dims, dtype):
        return bb.emit(relax.call_tir(bb.add_func(funcs[name],name),params,relax.TensorStructInfo(dims,dtype)))
    with bb.function("main",list(args.values())):
        limit = args["cutoff"] if route == "C1" else relax.const([2147483647],"int32")
        codebook = [args["centers"], args["norms"]] if shared_codebook else [args["heads"]]
        mask = call(mask_name,[args["a"], *codebook, limit],(m//tm,k//tk),"int8")
        if route == "C1":
            partial = call(pq_name,[mask,args["lut"]],(m,n),"int32")
            out = call("uq",[mask,args["a"],args["packed"],partial,args["pq_ratio"],args["uq_ratio"]],(m,n),"int8")
        else:
            out = call(pq_name,[mask,args["lut"],args["pq_ratio"]],(m,n),"int8")
        bb.emit_func_output(out)
    return bb.get(),tuple(args)
