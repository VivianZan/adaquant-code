"""CUDA candidates for shared codebooks and warp-level PQ reductions."""
from math import gcd

import numpy as np
from tvm.script import tir as T


def centroid_norms(centers):
    if centers.ndim != 3 or centers.dtype != np.int8:
        raise ValueError("Expected signed int8 centers [Nc, tm, tk]")
    wide = centers.astype("int32")
    return (wide * wide).sum(axis=(1, 2), dtype="int32")


def shared_mask(shape, mixed, threads, group_rows):
    m, k, _, nc, tm, tk = shape
    rows, groups = m // tm, k // tk
    if rows % group_rows or groups % group_rows or rows * groups % threads:
        raise ValueError("Incomplete mask tile")

    @T.prim_func
    def mask(a: T.Buffer((m, k), "int8"), centers: T.Buffer((nc, tm, tk), "int8"),
             norms: T.Buffer((nc,), "int32"), cutoff: T.Buffer((1,), "int32"),
             ids: T.Buffer((rows, groups), "int8")):
        T.func_attr({"tir.noalias": True})
        best = T.alloc_buffer((1,), "int32", scope="local")
        idx = T.alloc_buffer((1,), "int8", scope="local")
        dot = T.alloc_buffer((1,), "int32", scope="local")
        length = T.alloc_buffer((1,), "int32", scope="local")
        for block in T.thread_binding(rows * groups // threads, thread="blockIdx.x"):
            for lane in T.thread_binding(threads, thread="threadIdx.x"):
                v = block * threads + lane
                row = v // (groups * group_rows) * group_rows + (v // (groups // group_rows)) % group_rows
                group = v % (groups // group_rows) + (v // groups) % group_rows * (groups // group_rows)
                best[0] = 2147483647
                idx[0] = T.int8(-1)
                length[0] = 0
                if mixed:
                    for r, q in T.grid(tm, tk // 4):
                        h = group * tk + 4 * q
                        x = T.reinterpret("int32", a[row * tm + r, h:h + 4])
                        length[0] = T.call_pure_extern("int32", "__dp4a", x, x, length[0])
                for c in T.unroll(nc):
                    dot[0] = 0
                    for r, q in T.grid(tm, tk // 4):
                        h = group * tk + 4 * q
                        x = T.reinterpret("int32", a[row * tm + r, h:h + 4])
                        y = T.reinterpret("int32", centers[c, r, q * 4:q * 4 + 4])
                        dot[0] = T.call_pure_extern("int32", "__dp4a", x, y, dot[0])
                    score = norms[c] - 2 * dot[0]
                    if score < best[0]:
                        best[0] = score
                        idx[0] = T.Cast("int8", c)
                if mixed:
                    ids[row,group] = T.if_then_else(length[0] + best[0] <= cutoff[0], idx[0], T.int8(-1))
                else:
                    ids[row,group] = idx[0]
    return mask


def mma_shared_mask(shape, mixed, threads):
    """SM80+ INT8 MMA for 16 adjacent K groups and one shared codebook."""
    m, k, _, nc, tm, tk = shape
    rows, groups = m // tm, k // tk
    if nc != 8 or tm * tk != 32 or groups % 16 or threads < 32:
        return None
    warps = rows * (groups // 16)
    block_warps = gcd(threads // 32, warps)

    @T.prim_func
    def mask(a: T.Buffer((m, k), "int8"), centers: T.Buffer((nc, tm, tk), "int8"),
             norms: T.Buffer((nc,), "int32"), cutoff: T.Buffer((1,), "int32"),
             ids: T.Buffer((rows, groups), "int8")):
        T.func_attr({"tir.noalias": True})
        x = T.alloc_buffer((4,), "int32", scope="local")
        y = T.alloc_buffer((2,), "int32", scope="local")
        dot = T.alloc_buffer((4,), "int32", scope="local")
        xx = T.alloc_buffer((1,), "int32", scope="local")
        best = T.alloc_buffer((1,), "int32", scope="local")
        table = T.decl_buffer((nc, 32), "int8", data=centers.data)
        for block in T.thread_binding(warps // block_warps, thread="blockIdx.x"):
            for tx in T.thread_binding(block_warps * 32, thread="threadIdx.x"):
                warp = block * block_warps + tx // 32
                row = warp // (groups // 16)
                # Four lanes share two activation tiles (g and g+8). Each
                # lane provides four bytes from each half of the 32-byte K axis.
                r = (tx % 32) // 4
                lane = tx % 4
                g = warp % (groups // 16) * 16 + r
                for half in T.unroll(2):
                    off = lane * 4 + half * 16
                    y[half] = T.reinterpret("int32", table[r, off:off+4])
                    for j in T.unroll(2):
                        h = (g + j * 8) * tk + off % tk
                        x[2*half+j] = T.reinterpret("int32", a[row*tm+off//tk, h:h+4])
                        dot[2*half+j] = 0
                T.evaluate(T.ptx_mma("m16n8k32", "row", "col", "int8", "int8", "int32",
                                     x.data, 0, y.data, 0, dot.data, 0, False, dtype="int32"))
                for j in T.unroll(2):
                    if mixed:
                        xx[0] = T.call_pure_extern("int32", "__dp4a", x[j], x[j], 0)
                        xx[0] = T.call_pure_extern("int32", "__dp4a", x[j+2], x[j+2], xx[0])
                    # MMA produces scores for two center IDs per lane.
                    c = 2 * lane
                    best[0] = T.min((norms[c] - 2*dot[2*j]) * 8 + c,
                                    (norms[c+1] - 2*dot[2*j+1]) * 8 + c + 1)
                    for s in T.unroll(2):
                        if mixed:
                            xx[0] += T.call_pure_extern(
                                "int32", "__shfl_xor_sync", T.uint32(0xffffffff), xx[0], 1 << s)
                        other = T.call_pure_extern(
                            "int32", "__shfl_xor_sync", T.uint32(0xffffffff), best[0], 1 << s)
                        best[0] = T.min(best[0], other)
                    if lane == 0:
                        code = T.Cast("int8", best[0] & 7)
                        if mixed:
                            ids[row,g+j*8] = T.if_then_else(xx[0] + (best[0] >> 3) <= cutoff[0],
                                                            code, T.int8(-1))
                        else:
                            ids[row,g+j*8] = code
    return mask


def warp_pq(shape, mixed, parts, threads, unroll, items=1):
    m, k, n, nc, tm, tk = shape
    groups = k // tk
    cols = 32 // parts
    tile_cols = threads // parts
    stages = parts.bit_length() - 1
    if parts not in (1, 2, 4, 8) or threads % 32 or n % (tile_cols * items) or groups % (parts * unroll):
        raise ValueError("Invalid PQ tile")

    @T.macro
    def reduce(mask, lut, row, col, part, acc):
        for i in T.unroll(items):
            acc[i] = 0
        for outer in T.serial(groups // (parts * unroll)):
            for inner in T.unroll(unroll):
                g = part * (groups // parts) + outer * unroll + inner
                code = T.Cast("int32", mask[row // tm, g])
                if not mixed or code >= 0:
                    for i in T.unroll(items):
                        acc[i] += T.Cast("int32", lut[g, code, col + i * tile_cols, row % tm])
        for stage in T.unroll(stages):
            for i in T.unroll(items):
                acc[i] += T.tvm_warp_shuffle_down(T.uint32(0xffffffff), acc[i], 16 >> stage, 32, 32)

    @T.prim_func
    def pq(mask: T.Buffer((m // tm, groups), "int8"), lut: T.Buffer((groups, nc, n, tm), "int8"),
           output: T.Buffer((m, n), "int32")):
        T.func_attr({"tir.noalias": True})
        acc = T.alloc_buffer((items,), "int32", scope="local")
        for row in T.thread_binding(m, thread="blockIdx.y"):
            for block in T.thread_binding(n // (tile_cols * items), thread="blockIdx.x"):
                for tx in T.thread_binding(threads, thread="threadIdx.x"):
                    col = block * tile_cols * items + (tx // 32) * cols + tx % cols
                    part = (tx % 32) // cols
                    reduce(mask, lut, row, col, part, acc)
                    if part == 0:
                        for i in T.unroll(items):
                            output[row,col + i * tile_cols] = acc[i]

    @T.prim_func
    def final(mask: T.Buffer((m // tm, groups), "int8"), lut: T.Buffer((groups, nc, n, tm), "int8"),
              scale: T.Buffer((n,), "float32"), output: T.Buffer((m, n), "int8")):
        T.func_attr({"tir.noalias": True})
        acc = T.alloc_buffer((items,), "int32", scope="local")
        for row in T.thread_binding(m, thread="blockIdx.y"):
            for block in T.thread_binding(n // (tile_cols * items), thread="blockIdx.x"):
                for tx in T.thread_binding(threads, thread="threadIdx.x"):
                    col = block * tile_cols * items + (tx // 32) * cols + tx % cols
                    part = (tx % 32) // cols
                    reduce(mask, lut, row, col, part, acc)
                    if part == 0:
                        for i in T.unroll(items):
                            c = col + i * tile_cols
                            value = T.Cast("float32", acc[i]) * scale[c]
                            output[row,c] = T.Cast("int8", T.nearbyint(T.max(-128.0, T.min(127.0,value))))
    return pq if mixed else final


def schedule_uq(sch, factors=None):
    """Sample row warps per CTA, output columns per lane and K tile unrolling."""
    gemm = sch.get_block("gemm")
    ballot = sch.get_block("ballot")
    store = sch.get_block("store")
    sch.set_scope(gemm, 0, "local")
    sch.set_scope(ballot, 0, "local")
    row, tile, lane, group = sch.get_loops(gemm)

    def factor(loop, candidates, index):
        extent = int(sch.get(loop).extent)
        choices = [v for v in candidates if extent % v == 0]
        if factors is not None:
            return max(v for v in choices if v <= factors[index])
        # TVM 0.19 reloads [1.0] as an integer probability in JSON traces.
        if len(choices) == 1:
            return choices[0]
        return sch.sample_categorical(choices, [1 / len(choices)] * len(choices))

    bx, warp = sch.split(row, [None, factor(row, (1, 2, 4, 8, 16), 0)])
    by, col = sch.split(tile, [None, factor(tile, (1, 2, 3, 4), 1)])
    batch, inner = sch.split(group, [None, 32])
    outer, unrolled = sch.split(inner, [None, factor(inner, (4, 8, 16, 32), 2)])
    sch.reorder(by, bx, warp, lane, batch, outer, unrolled, col)
    sch.bind(bx, "blockIdx.x")
    sch.bind(by, "blockIdx.y")
    tx = sch.fuse(warp, lane)
    sch.bind(tx, "threadIdx.x")
    sch.compute_at(ballot, batch)
    sch.reverse_compute_at(store, tx)
    sch.decompose_reduction(gemm, batch)
    sch.unroll(col)
    sch.unroll(unrolled)
