"""Fuse projection boundaries into scheduled BERT TIR before CUDA code generation."""
from tvm import tir


def extend(func, body, buffers, extra):
    params = list(func.params)
    for buf in extra:
        handle = tir.Var(buf.name + "_handle", "handle")
        params.append(handle)
        buffers[handle] = buf
    return tir.PrimFunc(params, body, func.ret_type, buffers, func.attrs)


def split_mask_rows(func):
    """Spread the four row tiles of tiled_dp4a over four CTAs after adding FP32 loads."""
    block = func.body.block.body
    if not isinstance(block, tir.For) or block.thread_binding.thread_tag != "blockIdx.x":
        raise ValueError("Expected tiled MaskGen block layout")
    # In this schedule each lane owns four rows. Keep the local array
    # indices constant while offsetting only the base row of its tile.
    bx = block.loop_var
    inner = tir.stmt_functor.substitute(block.body, {bx: bx // 4})
    rows, loops = [], []

    def retile(node):
        if isinstance(node, tir.LetStmt) and node.var.name == "row":
            rows.append(True)
            return tir.LetStmt(node.var, node.value + bx % 4, node.body)
        if isinstance(node, tir.For) and node.loop_var.name == "i" and int(node.extent) == 4:
            loops.append(True)
            return tir.stmt_functor.substitute(node.body, {node.loop_var: 0})
        return node

    inner = tir.stmt_functor.ir_transform(inner, None, retile, ["tir.LetStmt", "tir.For"])
    if len(rows) != 1 or len(loops) != 3:
        raise ValueError("Expected four-tile MaskGen schedule")
    outer = tir.For(bx, 0, block.extent * 4, block.kind, inner, block.thread_binding)
    body = tir.stmt_functor.ir_transform(func.body, lambda node: outer if node.same_as(block) else None,
                                         None, ["tir.For"])
    return func.with_body(body)


def input_pass(mixed):
    """Quantize each FP32 tile once in MaskGen. Only C1 materializes A8 for UQ."""
    @tir.transform.prim_func_pass(opt_level=0)
    def fuse(func, mod, ctx):
        buffers = dict(func.buffer_map)
        old = buffers[func.params[0]]
        raw = tir.decl_buffer(old.shape, "float32", name="activation")
        scale = tir.decl_buffer((1,), "float32", name="scale")
        x = tir.decl_buffer((old.shape[0] * old.shape[1],), "float32", data=raw.data)
        a = tir.decl_buffer(x.shape, "int8", data=old.data)
        buffers[func.params[0]] = raw
        writes = []

        def rewrite(stmt):
            value = stmt.value
            if not (isinstance(value, tir.Call) and value.op.name == "tir.reinterpret"):
                return stmt
            read = value.args[0]
            if not isinstance(read, tir.BufferLoad) or not read.buffer.data.same_as(old.data):
                return stmt
            ramp, = read.indices
            if not isinstance(ramp, tir.Ramp) or int(ramp.stride) != 1 or int(ramp.lanes) != 16:
                raise ValueError("Fused MaskGen requires the tiled 2x16 load")
            writes.append(True)
            seq = []
            for j in range(4):
                off = ramp.base + 4*j
                vals = []
                for i in range(4):
                    v = tir.call_pure_extern("float32", "__fdiv_rn", x[off+i], scale[0])
                    q = tir.call_pure_extern("int32", "__float2int_rn", tir.max(-127., tir.min(127., v)))
                    vals.append((q & 255) << (8*i))
                word = tir.Var("word", "int32")
                packed = vals[0] | vals[1] | vals[2] | vals[3]
                local = tir.BufferStore(stmt.buffer, word, [stmt.indices[0].base + j])
                if mixed:
                    save = tir.BufferStore(a, tir.reinterpret("int8x4", word), [tir.Ramp(off, 1, 4)])
                    local = tir.SeqStmt([local, save])
                seq.append(tir.LetStmt(word, packed, local))
            return tir.SeqStmt(seq)

        body = tir.stmt_functor.ir_transform(func.body, None, rewrite, ["tir.BufferStore"])
        if not writes:
            raise ValueError("No tiled MaskGen load found")
        return extend(func, body, buffers, [scale, old] if mixed else [scale])
    return fuse


def output_pass(func):
    """Preserve INT8 rounding/saturation in the last kernel and adapt it to GGML."""
    buffers = dict(func.buffer_map)
    param = func.params[-1]
    old = buffers[param]
    m, n = old.shape
    new = tir.decl_buffer((m, n), "float32", name="projection")
    flat = tir.decl_buffer((m*n,), "float32", data=new.data)
    scale = tir.decl_buffer((n,), "float32", name="out_scale")
    bias = tir.decl_buffer((n,), "float32", name="bias")
    residual = tir.decl_buffer((m*n,), "float32", name="residual")
    stores = []

    def rewrite(stmt):
        if not stmt.buffer.data.same_as(old.data):
            return stmt
        if stmt.value.dtype != "int8":
            raise ValueError("Expected a requantized INT8 store")
        stores.append(True)
        i, = stmt.indices
        c = i % n
        v = tir.call_pure_extern("float32", "__fmul_rn", tir.Cast("float32", stmt.value), scale[c])
        return tir.BufferStore(flat, (v + bias[c]) + residual[i], [i])

    body = tir.stmt_functor.ir_transform(func.body, None, rewrite, ["tir.BufferStore"])
    if not stores:
        raise ValueError("Missing output store")
    buffers[param] = new
    # GGML may reuse the residual's storage as the destination.
    result = extend(func, body, buffers, [scale, bias, residual])
    return result.without_attr("tir.noalias")


def projection_passes(name):
    if name in ("maskgen", "maskgen_c2"):
        return [(3, input_pass(name == "maskgen"))]
    if name in ("uq", "pq_final"):
        @tir.transform.prim_func_pass(opt_level=0)
        def fuse_output(func, mod, ctx):
            return output_pass(func)
        return [(3, fuse_output)]
    if name in ("pq", "int8_mask", "int8_uq", "int8_final"):
        return []
    raise ValueError(name)
