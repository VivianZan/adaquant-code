#include "llama.h"
#include <cuda_runtime_api.h>
#include <vector>
#include <cmath>
#include <stdexcept>

extern "C" void aq_inputs(int *, void *);
extern "C" void aq_reset();

namespace {
llama_model *model = nullptr;
llama_context *ctx = nullptr;
int *features = nullptr;
void *mask = nullptr;
std::vector<void *> allocations;
bool initialized = false;
constexpr int length = 128;
} // namespace
extern "C" void *aq_buffer(const void *data, size_t size) {
    void *gpu = nullptr;
    if (!size || cudaMalloc(&gpu, size) != cudaSuccess)
        return nullptr;
    allocations.push_back(gpu);
    if (data && cudaMemcpy(gpu, data, size, cudaMemcpyHostToDevice) != cudaSuccess)
        return nullptr;
    return gpu;
}
extern "C" int aq_open(const char *path) {
    if (ctx || cudaSetDevice(0) != cudaSuccess)
        return -1;
    llama_backend_init();
    initialized = true;
    auto dev = ggml_backend_dev_by_name("CUDA0");
    if (!dev)
        return -2;
    llama_model_tensor_buft_override placement[] = {{".*", ggml_backend_dev_buffer_type(dev)},
                                                    {nullptr, nullptr}};
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.tensor_buft_overrides = placement;
    model = llama_model_load_from_file(path, mp);
    if (!model || llama_model_n_cls_out(model) != 2)
        return -3;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = length;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.pooling_type = LLAMA_POOLING_TYPE_RANK;
    cp.embeddings = true;
    cp.flash_attn = true;
    ctx = llama_init_from_model(model, cp);
    if (!ctx)
        return -4;
    features = (int *)aq_buffer(nullptr, 2 * length * sizeof(int));
    mask = aq_buffer(nullptr, length * length * 2);
    if (!features || !mask)
        return -5;
    aq_inputs(features, mask);
    return 0;
}
extern "C" int aq_forward(int *inputs, float *out) {
    if (!ctx || cudaMemcpy(features, inputs + length, 2 * length * sizeof(int),
                           cudaMemcpyHostToDevice) != cudaSuccess)
        return -1;
    auto batch = llama_batch_get_one(inputs, length);
    if (llama_encode(ctx, batch))
        return -2;
    llama_synchronize(ctx);
    const float *y = llama_get_embeddings_seq(ctx, 0);
    if (!y || !std::isfinite(y[0]) || !std::isfinite(y[1]))
        return -3;
    out[0] = y[0];
    out[1] = y[1];
    return 0;
}
extern "C" void aq_close() {
    aq_reset();
    if (ctx)
        llama_free(ctx);
    if (model)
        llama_model_free(model);
    if (initialized)
        llama_backend_free();
    initialized = false;
    ctx = nullptr;
    model = nullptr;
    for (auto p : allocations)
        cudaFree(p);
    allocations.clear();
}
