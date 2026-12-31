# AdaQuant Deployment

## Model packaging and inference

| Component | Role |
| --- | --- |
| [convert.py](convert.py) | Checks the model configuration and all 72 projection records in a model export, then packages the weights, runtime code, and selected kernel records. |
| [build.sh](build.sh) | Compiles the CUDA kernels and native backend and generates the GGUF model. |
| [e2e/](e2e/) | Integrates AdaQuant with llama.cpp and GGML. The runtime processes one question-sentence pair at a time. |
| [run.py](run.py) and [run.sh](run.sh) | Handle prediction, comparison with exported outputs, validation accuracy, and latency measurements. |

## TVM operators

| Component | Role |
| --- | --- |
| [tvm_ops/operators/](tvm_ops/operators/) | Defines GPU kernels for tile routing, product quantization (PQ) lookups, and uniform quantization (UQ) with 8-bit activations and 4-bit weights. It also handles kernel fusion and schedule tuning. |
| [tvm_ops/best_ops/](tvm_ops/best_ops/) | Stores tuned TVM kernel definitions and manifests by GPU architecture and matrix shape. |
| [tvm_ops/check.py](tvm_ops/check.py) | Compares individual GPU kernels and compiled TVM Relax graphs against reference calculations. |
