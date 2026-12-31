// Included in a private copy of ggml-cuda.cu for the pinned BERT graph.
// Exactly one model per process. Registration remains immutable during replay.
#include <map>
#include <algorithm>
#include <cuda.h>
namespace {
int tir_launches = 0;
struct TirKernel {
    CUmodule module = nullptr;
    CUfunction fn = nullptr;
    int dims[6], order[10], count;

    void launch(cudaStream_t stream, std::initializer_list<void *> args) const {
        GGML_ASSERT(fn && int(args.size()) == count);
        void *values[10], *params[10];
        for (int i = 0; i < count; ++i) {
            values[i] = args.begin()[order[i]];
            params[i] = &values[i];
        }
        ++tir_launches;
        GGML_ASSERT(cuLaunchKernel(fn, dims[0], dims[1], dims[2], dims[3], dims[4], dims[5],
                                   0, stream, params, nullptr) == CUDA_SUCCESS);
    }
};
enum { MASKGEN, PQ, UQ, PQ_FINAL, MASKGEN_C2, A8_MASK, A8_UQ, A8_FINAL, NUM_KERNELS };
TirKernel kernels[2][NUM_KERNELS];
} // namespace

extern "C" int aq_load_tir(int k, int slot, const char *path, const char *symbol,
                            const int *dims, const int *order, int count) {
    if ((k != 768 && k != 3072) || slot < 0 || slot >= NUM_KERNELS || count < 1 || count > 10)
        return -1;
    auto &kernel = kernels[k == 3072][slot];
    if (kernel.module) return -2;
    for (int i = 0; i < count; ++i)
        if (order[i] < 0 || order[i] >= count) return -3;
    kernel.count = count;
    std::copy_n(order, count, kernel.order);
    std::copy_n(dims, 6, kernel.dims);
    CUresult code = cuModuleLoad(&kernel.module, path);
    if (code != CUDA_SUCCESS) return code;
    return cuModuleGetFunction(&kernel.fn, kernel.module, symbol);
}

// Parameter slots are allocated once by runtime.register. No allocation during graph capture.
static void project(cudaStream_t stream, void **p, int k, int mode, bool a8, void *q) {
    auto &ops = kernels[k == 3072];
    if (a8)
        ops[A8_MASK].launch(stream, {p[9], p[1], p[2], p[10]});
    else if (mode == 1)
        ops[MASKGEN].launch(stream, {p[0], p[1], p[2], p[10], p[3], p[9]});
    else
        ops[MASKGEN_C2].launch(stream, {p[0], p[1], p[2], p[10], p[3]});
    if (mode == 1) {
        ops[PQ].launch(stream, {p[10], p[5], p[14]});
        if (q)
            ops[A8_UQ].launch(stream, {p[10], p[9], p[4], p[14], p[7], p[6], q});
        else
            ops[UQ].launch(stream, {p[10], p[9], p[4], p[14], p[7], p[6], p[12], p[11], p[8], p[13]});
    } else {
        GGML_ASSERT(mode == 2);
        if (q)
            ops[A8_FINAL].launch(stream, {p[10], p[5], p[7], q});
        else
            ops[PQ_FINAL].launch(stream, {p[10], p[5], p[7], p[12], p[11], p[8], p[13]});
    }
    CUDA_CHECK(cudaGetLastError());
}

extern "C" void aq_tir_project(cudaStream_t stream, void **p, int k, int mode) {
    project(stream, p, k, mode, false, nullptr);
}

namespace {
struct Projection {
    void *params[15];
    int k, mode, hits;
    bool a8 = false, norm = false, identity_rows = false;
};
std::map<std::string, Projection> projections;
cudaGraphExec_t executable = nullptr;
std::vector<void *> addresses;
int *segments = nullptr;
half *padding = nullptr;
bool capture_next = false;
int segment_calls = 0, mask_calls = 0;
constexpr int length = 128;
__global__ void segment_add(float *y, const float *x, const float *table, const int *inputs,
                            half *mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = x[i] + table[inputs[i / 768] * 768 + i % 768];
    if (i < length * length)
        mask[i] = __float2half(inputs[length + i % length] ? 0.f : -INFINITY);
}
} // namespace
extern "C" void aq_inputs(int *types, half *mask) {
    segments = types;
    padding = mask;
}
extern "C" void aq_register(const char *name, void **params, int k, int mode) {
    auto &op = projections[name];
    std::copy_n(params, 15, op.params);
    op.k = k;
    op.mode = mode;
    op.hits = 0;
}
extern "C" void aq_reset() {
    if (executable)
        CUDA_CHECK(cudaGraphExecDestroy(executable));
    executable = nullptr;
    capture_next = false;
    for (auto &group : kernels)
        for (auto &kernel : group) {
            if (kernel.module) cuModuleUnload(kernel.module);
            kernel = {};
        }
    projections.clear();
    addresses.clear();
    segments = nullptr;
    padding = nullptr;
}
extern "C" int aq_verify() {
    if (segment_calls != 1 || mask_calls != 12)
        return -1;
    int expected = 0;
    for (const auto &v : projections) {
        if (v.second.hits != 1)
            return -2;
        const auto &op = v.second;
        if (kernels[op.k == 3072][A8_MASK].fn && !op.a8) return -4;
        if (v.first.find(".attn_output.") != std::string::npos || v.first.find(".ffn_down.") != std::string::npos) {
            if (kernels[op.k == 3072][A8_UQ].fn && !op.norm) return -5;
        }
        expected += v.second.mode == 1 ? 3 : 2;
    }
    if (tir_launches != expected)
        return -3;
    capture_next = true;
    return 0;
}
static bool aq_begin(ggml_cgraph *g, cudaStream_t stream) {
    if (!segments)
        return false;
    if (executable || capture_next) {
        std::vector<void *> current;
        for (int j = 0; j < g->n_nodes; j++) {
            auto *node = g->nodes[j];
            current.push_back(node->data);
            for (auto *src : node->src)
                if (src)
                    current.push_back(src->data);
        }
        if (executable && current == addresses) {
            CUDA_CHECK(cudaGraphLaunch(executable, stream));
            return true;
        }
        if (executable) {
            CUDA_CHECK(cudaGraphExecDestroy(executable));
            executable = nullptr;
            capture_next = true;
        }
        addresses.swap(current);
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    }
    tir_launches = segment_calls = mask_calls = 0;
    for (auto &v : projections) {
        v.second.hits = 0;
        v.second.a8 = v.second.norm = false;
    }
    return false;
}
static void aq_end(cudaStream_t stream) {
    if (!capture_next)
        return;
    cudaGraph_t graph;
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
    CUDA_CHECK(cudaGraphLaunch(executable, stream));
    CUDA_CHECK(cudaGraphDestroy(graph));
    capture_next = false;
}
// Only elide a GGML intermediate if its only reader is the next fused node.
static bool only_reader(ggml_cgraph *g, int i, ggml_tensor *t) {
    if (t->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
    for (int j = i + 2; j < g->n_nodes; ++j)
        for (auto *src : g->nodes[j]->src)
            if (src == t) return false;
    return true;
}

static __device__ int8_t aq_quant(float x, float scale) {
    return __float2int_rn(fmaxf(-127.f, fminf(127.f, __fdiv_rn(x, scale))));
}

struct QkvOutputs {
    int8_t *data[3];
    const float *scale[3];
};

// Preserve both FP32 rounding steps of GGML MUL + ADD. The residual and any
// C0 projection still read the FP32 value. Each routed projection owns its scale.
static __global__ void aq_affine8(const float *x, const float *weight, const float *bias,
                                 float *out, QkvOutputs outputs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int c = i % 768;
    float v = __fadd_rn(__fmul_rn(x[i], weight[c]), bias[c]);
    out[i] = v;
    #pragma unroll
    for (int j = 0; j < 3; ++j)
        if (outputs.data[j])
            outputs.data[j][i] = aq_quant(v, *outputs.scale[j]);
}

static bool aq_qkv_affine(ggml_cgraph *g, int i, cudaStream_t stream) {
    if (i + 2 >= g->n_nodes) return false;
    auto *mul = g->nodes[i], *add = g->nodes[i+1];
    if (mul->src[0]->op != GGML_OP_NORM || add->op != GGML_OP_ADD || add->src[0] != mul)
        return false;
    QkvOutputs outputs{};
    int count = 0;
    // The pinned BERT graph emits independent Q/K/V projections on the same
    // affine output. Inspect consumers, since one or more can be native C0.
    for (int j = i+2; j < g->n_nodes; ++j) {
        auto *mm = g->nodes[j];
        if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != add) continue;
        auto it = projections.find(mm->src[0]->name);
        if (it == projections.end()) continue;
        const auto &name = it->first;
        if (name.find(".attn_q.") == std::string::npos &&
            name.find(".attn_k.") == std::string::npos &&
            name.find(".attn_v.") == std::string::npos) continue;
        auto &op = it->second;
        GGML_ASSERT(count < 3 && op.k == 768 && op.params[9] && !op.a8);
        outputs.data[count] = (int8_t *)op.params[9];
        outputs.scale[count++] = (const float *)op.params[3];
        op.a8 = true;
    }
    if (!count) return false;
    auto *x = mul->src[0], *w = mul->src[1], *b = add->src[1];
    GGML_ASSERT(only_reader(g, i, mul) && ggml_are_same_shape(x, mul) &&
                ggml_are_same_shape(x, add) && x->ne[0] == 768 && ggml_nrows(x) == length &&
                ggml_nelements(w) == 768 && ggml_nelements(b) == 768);
    for (auto *t : {x, w, b, mul, add})
        GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
    aq_affine8<<<length * 3, 256, 0, stream>>>((float *)x->data, (float *)w->data,
                                              (float *)b->data, (float *)add->data, outputs);
    return true;
}

// llama_encode always requests all 128 outputs in this session. The pinned
// llm_graph_input_out_ids::set_input fills i -> i when n_outputs == n_tokens.
// Confirm once on the uncaptured forward, never synchronize inside capture.
static bool aq_identity_rows(ggml_tensor *ids, cudaStream_t stream) {
    if (ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) || ggml_nelements(ids) != length)
        return false;
    int32_t rows[length];
    CUDA_CHECK(cudaMemcpyAsync(rows, ids->data, sizeof(rows), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < length; ++i)
        if (rows[i] != i) return false;
    return true;
}

static __global__ void aq_cont8(const float *x, int8_t *out, const float *scale, int head, int token) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = aq_quant(x[i % 64 + (i % 768 / 64) * head + (i / 768) * token], *scale);
}

static __global__ void aq_gelu8(const float *x, const float *bias, int8_t *out, const float *scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = __fadd_rn(x[i], bias[i % 3072]);
    float y = 0.5f*v*(1.0f + tanhf(0.7978845608028654f*v*(1.0f + 0.044715f*v*v)));
    out[i] = aq_quant(y, *scale);
}

// Match ggml-cuda norm_f32<32> reduction order for hidden size 768.
static __global__ void aq_norm8(const int8_t *q, const float *scale, const float *bias,
                               const float *skip, const int32_t *ids, float *dst, float eps) {
    int row = ids ? ids[blockIdx.x] : blockIdx.x;
    float values[24];
    float2 mv = make_float2(0.f, 0.f);
    #pragma unroll
    for (int j = 0; j < 24; ++j) {
        int c = threadIdx.x + j * 32, i = row * 768 + c;
        float v = __fadd_rn(__fadd_rn(__fmul_rn(float(q[i]), scale[c]), bias[c]), skip[i]);
        values[j] = v;
        mv.x += v;
        mv.y += v * v;
    }
    mv = warp_reduce_sum(mv);
    float mean = mv.x / 768;
    float var = mv.y / 768 - mean * mean;
    float inv = rsqrtf(var + eps);
    #pragma unroll
    for (int j = 0; j < 24; ++j)
        dst[blockIdx.x * 768 + threadIdx.x + j * 32] = (values[j] - mean) * inv;
}

static bool aq_run(ggml_cgraph *g, int *index, ggml_backend_cuda_context &ctx) {
    if (!segments)
        return false;
    auto *node = g->nodes[*index];
    if (node->op == GGML_OP_ADD && std::string(node->src[1]->name) == "token_types.weight (view)") {
        auto *table = node->src[1]->view_src;
        GGML_ASSERT(table && table->type == GGML_TYPE_F32 && ggml_nelements(table) == 2 * 768 &&
                    node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
                    ggml_nelements(node) == length * 768);
        segment_add<<<length * 768 / 256, 256, 0, ctx.stream()>>>(
            (float *)node->data, (const float *)node->src[0]->data, (const float *)table->data,
            segments, padding);
        ++segment_calls;
        return true;
    }
    if (node->op == GGML_OP_SOFT_MAX) {
        GGML_ASSERT(node->src[1] && node->src[1]->type == GGML_TYPE_F16 && node->ne[0] == length &&
                    node->ne[1] == length && node->src[1]->nb[1] == length * sizeof(half) &&
                    node->src[1]->ne[2] == 1);
        ggml_tensor dst = *node, mask = *node->src[1];
        mask.data = padding;
        dst.src[1] = &mask;
        ++mask_calls;
        return ggml_cuda_compute_forward(ctx, &dst);
    }
    int i = *index;
    if (kernels[0][A8_MASK].fn && node->op == GGML_OP_MUL && aq_qkv_affine(g, i, ctx.stream())) {
        ++*index;
        return true;
    }
    bool gelu = node->op == GGML_OP_ADD;
    int last = i + int(gelu);
    if (kernels[0][A8_MASK].fn && (gelu || node->op == GGML_OP_CONT) && last + 1 < g->n_nodes) {
        auto *act = g->nodes[last], *mm = g->nodes[last + 1];
        if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != act) return false;
        auto found = projections.find(mm->src[0]->name);
        if (found == projections.end()) return false;
        // Q/K/V can also follow a LayerNorm affine ADD. They share its FP32 output.
        const char *kind = gelu ? ".ffn_down." : ".attn_output.";
        if (found->first.find(kind) == std::string::npos) return false;
        auto &op = found->second;
        auto *src = node->src[0];
        GGML_ASSERT(src->type == GGML_TYPE_F32 && ggml_nelements(src) == length * op.k &&
                    only_reader(g, last, act));
        auto *dst = (int8_t *)op.params[9];
        auto *scale = (const float *)op.params[3];
        if (gelu) {
            auto *b = node->src[1];
            GGML_ASSERT(op.k == 3072 && act->op == GGML_OP_UNARY && act->src[0] == node &&
                        ggml_get_unary_op(act) == GGML_UNARY_OP_GELU && only_reader(g, i, node) &&
                        ggml_is_contiguous(src) && src->ne[0] == 3072 && b->type == GGML_TYPE_F32 &&
                        ggml_nelements(b) == 3072 && ggml_is_contiguous(b));
            aq_gelu8<<<length * 12, 256, 0, ctx.stream()>>>((float *)src->data, (float *)b->data, dst, scale);
        } else {
            GGML_ASSERT(op.k == 768 && src->ne[0] == 64 && src->ne[1] == 12 &&
                        src->ne[2] == length && src->nb[0] == sizeof(float));
            aq_cont8<<<length * 3, 256, 0, ctx.stream()>>>((float *)src->data, dst, scale,
                                                          src->nb[1]/4, src->nb[2]/4);
        }
        op.a8 = true;
        *index = last;
        return true;
    }
    if (node->op != GGML_OP_MUL_MAT)
        return false;
    auto it = projections.find(node->src[0]->name);
    if (it == projections.end())
        return false;
    auto &op = it->second;
    auto *x = node->src[1];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && x->ne[0] == op.k &&
                node->ne[0] == 768 && ggml_nrows(x) == length && ggml_nrows(node) == length &&
                ggml_is_contiguous(x) && ggml_is_contiguous(node));
    ++op.hits;
    void *args[15];
    std::copy_n(op.params, 15, args);
    args[0] = x->data;
    args[12] = node->data;
    bool residual = it->first.find(".attn_output.") != std::string::npos ||
                    it->first.find(".ffn_down.") != std::string::npos;
    ggml_tensor *gather = nullptr;
    {
        // This BERT graph has a fixed single-consumer projection -> bias -> optional residual
        // chain.
        auto next = [&](int offset, ggml_op kind) {
            GGML_ASSERT(*index + offset < g->n_nodes);
            auto *t = g->nodes[*index + offset];
            GGML_ASSERT(t->op == kind && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                        ggml_are_same_shape(t, node));
            return t;
        };
        auto *bias = next(1, GGML_OP_ADD);
        GGML_ASSERT(bias->src[0] == node && bias->src[1]->type == GGML_TYPE_F32 &&
                    ggml_nelements(bias->src[1]) == 768 && ggml_is_contiguous(bias->src[1]));
        args[8] = bias->src[1]->data;
        args[12] = bias->data;
        int consumed = 1;
        if (residual) {
            if (it->first == "blk.11.attn_output.weight") {
                // gather(a, ids) + gather(b, ids) = gather(a+b, ids).
                gather = next(2, GGML_OP_GET_ROWS);
                auto *other = next(3, GGML_OP_GET_ROWS);
                auto *sum = next(4, GGML_OP_ADD);
                GGML_ASSERT(gather->src[0] == bias && gather->src[1] == other->src[1] &&
                            sum->src[0] == gather && sum->src[1] == other);
                args[13] = other->src[0]->data;
                if (!capture_next && op.a8)
                    op.identity_rows = aq_identity_rows(gather->src[1], ctx.stream());
                if (op.identity_rows) {
                    args[12] = sum->data;
                    gather = nullptr;
                } else {
                    args[12] = op.params[12]; // separate scratch for non-identity gather
                }
                consumed = 4;
            } else {
                auto *sum = next(2, GGML_OP_ADD);
                GGML_ASSERT(sum->src[0] == bias && ggml_are_same_shape(sum->src[1], node) &&
                            ggml_is_contiguous(sum->src[1]) && sum->src[1]->type == GGML_TYPE_F32);
                args[13] = sum->src[1]->data;
                args[12] = sum->data;
                consumed = 2;
            }
        }
        *index += consumed;
    }
    if (residual && op.a8 && kernels[op.k == 3072][A8_UQ].fn) {
        auto *sum = g->nodes[*index];
        GGML_ASSERT(*index + 1 < g->n_nodes && only_reader(g, *index, sum));
        auto *norm = g->nodes[++*index];
        GGML_ASSERT(norm->op == GGML_OP_NORM && norm->src[0] == sum && norm->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(norm, node) && ggml_is_contiguous(norm));
        auto *ids = gather ? gather->src[1] : nullptr;
        GGML_ASSERT(!ids || (ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) &&
                             ggml_nelements(ids) == length && args[13] != norm->data));
        float eps;
        memcpy(&eps, norm->op_params, sizeof(float));
        auto *q = (int8_t *)op.params[12];
        project(ctx.stream(), args, op.k, op.mode, true, q);
        aq_norm8<<<length, 32, 0, ctx.stream()>>>(q, (float *)args[11], (float *)args[8],
            (float *)args[13], ids ? (int32_t *)ids->data : nullptr, (float *)norm->data, eps);
        op.norm = true;
        return true;
    }
    project(ctx.stream(), args, op.k, op.mode, op.a8, nullptr);
    if (gather) {
        ggml_tensor src = *gather->src[0], dst = *gather;
        src.data = args[12];
        dst.src[0] = &src;
        dst.data = g->nodes[*index]->data;
        GGML_ASSERT(ggml_cuda_compute_forward(ctx, &dst));
    }
    return true;
}
