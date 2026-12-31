# AdaQuant

AdaQuant combines product quantization (PQ) and uniform quantization (UQ) within the same operator. This repository provides tools to train and evaluate quantized classifiers, export their parameters, and run inference on edge devices.

## Training

| Directory | Purpose |
| --- | --- |
| [training/data/](training/data/) | Prepare GLUE, CIFAR-10, CIFAR-100, and ImageNet inputs. Load pretrained classifiers and cache tokenized text. |
| [training/quant/](training/quant/) | Implement hybrid linear and convolutional layers, codebook matching, tile routing, and quantized lookup tables (LUTs). |
| [training/calibration/](training/calibration/) | Fit shared or per-group codebooks from valid QNLI activation tiles. |
| [training/training/](training/training/) | Calibrate classifiers, rank projections by sensitivity, run quantization-aware training, adjust layer assignments, and resume checkpoints. |
| [training/evaluation/](training/evaluation/) | Score classification splits and evaluate QNLI with fixed routing thresholds and simulated INT8 LUTs. |
| [training/export/](training/export/) | Pack 4-bit weights and export INT8 LUTs, codebooks, scales, thresholds, and convolution metadata. |

[platforms.py](training/platforms.py) defines the GPU tile presets. C0 uses UQ for every tile, C1 targets 70% PQ, and C2 uses PQ for every tile. The actual C1 fraction can vary under threshold routing.

## Deployment

| Directory | Purpose |
| --- | --- |
| [deployment/e2e/](deployment/e2e/) | Build and run the llama.cpp and GGML backend for BERT-base QNLI. |
| [deployment/tvm_ops/](deployment/tvm_ops/) | Check the numerical accuracy of TVM operators. |
| [deployment/tvm_ops/operators/](deployment/tvm_ops/operators/) | Define, fuse, and tune routing, lookup, and integer arithmetic kernels. |
| [deployment/tvm_ops/best_ops/](deployment/tvm_ops/best_ops/) | Store tuned TIR kernels and manifests by quantization format, GPU architecture, and operator shape. |

[convert.py](deployment/convert.py) requires a compatible BERT-base QNLI model ZIP. The classifier training command exports individual projections. Creating the deployment ZIP also requires compatible layer metadata, model configuration, vocabulary, and remaining weights. See the [deployment guide](deployment/README.md) for the archive format and device build instructions.
