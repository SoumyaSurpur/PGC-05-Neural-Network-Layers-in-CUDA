# PGC-05: Neural Network Layers in CUDA

> **Parallel and GPU Computing (PGC) — Experiment 5**

A custom **CUDA C++** implementation of a two-layer feed-forward neural network (**Linear + ReLU → Linear + Sigmoid**) that verifies GPU kernel correctness against a CPU reference implementation and compares kernel-only vs. end-to-end execution speed.

---

## Overview

This experiment focuses on **forward-pass inference** using hand-written CUDA kernels rather than high-level deep learning frameworks:

- **Linear layer (`linearLayerKernel`)**: Matrix multiplication with bias addition ($C = A \times B + \text{bias}$) using 2D thread blocks ($16 \times 16$).
- **ReLU activation (`reluActivationKernel`)**: Element-wise $\max(0, x)$ using 1D thread blocks (256 threads/block).
- **Sigmoid activation (`sigmoidActivationKernel`)**: Element-wise $\frac{1}{1 + e^{-x}}$ using 1D thread blocks (256 threads/block).
- **Unit testing & numerical validation**: Known-answer checks for each kernel followed by a full CPU-vs-GPU output comparison.
- **Dual timing methodology**: CUDA event timing (`cudaEventElapsedTime`) for device-resident kernels and wall-clock timing (`std::chrono::steady_clock`) for end-to-end host-to-device and device-to-host transfers.

---

## Network Architecture & Tensor Shapes

```mermaid
flowchart LR
    X["Input X (256 × 128)"] --> L1["Linear Layer 1 (W1: 128 × 64, b1: 64)"]
    L1 --> R["ReLU Activation"]
    R --> H["Hidden State (256 × 64)"]
    H --> L2["Linear Layer 2 (W2: 64 × 10, b2: 10)"]
    L2 --> S["Sigmoid Activation"]
    S --> O["Output (256 × 10)"]
```

| Parameter | Value | Description |
|---|---:|---|
| `kBatchSize` | `256` | Number of samples per forward pass |
| `kInputDim` | `128` | Input feature dimension |
| `kHiddenDim` | `64` | Hidden layer width |
| `kOutputDim` | `10` | Output layer width |
| `kBenchmarkRuns` | `20` | Repeated runs averaged for timing |
| `kBlockDim2D` | `16` | $16 \times 16$ thread block for linear layers |
| `kThreads1D` | `256` | 1D thread block size for activation kernels |
| `kTolerance` | `1e-4` | Maximum allowed CPU/GPU absolute error |

---

## Execution Pipeline

```mermaid
flowchart TD
    Init["Initialize deterministic inputs & weights"] --> Unit["Run kernel unit tests (Linear, ReLU, Sigmoid)"]
    Unit --> CPU["Benchmark CPU reference forward pass (20 runs)"]
    CPU --> Alloc["Allocate GPU buffers & copy tensors (H2D)"]
    Alloc --> Warmup["Warm-up GPU forward pass"]
    Warmup --> Kernel["Measure kernel-only time (CUDA Events)"]
    Kernel --> E2E["Measure end-to-end time (H2D + Kernels + D2H)"]
    E2E --> Check{"max |CPU - GPU| < 1e-4?"}
    Check -->|Yes| Pass["Validation PASSED"]
    Check -->|No| Fail["Validation FAILED"]
```

---

## Kernel Design Details

### 1. Linear Layer (`linearLayerKernel`)
Each CUDA thread maps to a single output coordinate `(row, col)` in matrix $C \in \mathbb{R}^{M \times N}$:

$$C[\text{row}][\text{col}] = \sum_{k=0}^{K-1} A[\text{row}][k] \cdot B[k][\text{col}] + \text{bias}[\text{col}]$$

The grid dimensions are computed as `ceil(N / 16) × ceil(M / 16)` with $16 \times 16$ threads per block.

### 2. Activation Kernels (`reluActivationKernel`, `sigmoidActivationKernel`)
Both activation layers operate in-place on flattened device buffers using 1D indexing (`blockIdx.x * blockDim.x + threadIdx.x`) with `256` threads per block and bounds checking for arbitrary tensor sizes.

---

## Environment & Execution Screenshots

### 1. GPU & CUDA Toolchain Verification
`nvidia-smi` and `nvcc --version` confirming an **NVIDIA RTX 4500 Ada Generation** GPU and **CUDA 13.4** (`V13.4.92`):

![GPU and CUDA Setup](screenshots/01_gpu_and_cuda_setup.jpg)

### 2. CUDA Memory Allocation & Kernel Launch Check
Verifying GPU memory allocation and basic kernel execution targeting `sm_89`:

![CUDA Kernel Test](screenshots/02_cuda_kernel_test.png)

### 3. Neural Network Compilation & Execution Output
Compiling `neural_network.cu` with `nvcc -O2 -arch=sm_89` and running unit tests, CPU vs. GPU benchmarks, and numerical validation:

![Neural Network Output](screenshots/03_neural_network_output.jpg)

---

## Performance Results & Analysis

Measured on an **NVIDIA RTX 4500 Ada Generation** (`-arch=sm_89`, CUDA 13.4) across four independent runs (each averaging 20 iterations):

| Run | CPU Avg (ms) | GPU Kernel-Only (ms) | GPU End-to-End (ms) | Kernel-Only Speedup | End-to-End Speedup | Max Diff |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | `0.717745` | `0.021043` | `0.091440` | `34.11×` | `7.85×` | `0.000000` |
| 2 | `0.728520` | `0.031587` | `0.077320` | `23.06×` | `9.42×` | `0.000000` |
| 3 | `0.720060` | `0.021248` | `0.084235` | `33.89×` | `8.55×` | `0.000000` |
| 4 | `0.719140` | `0.043459` | `0.180730` | `16.55×` | `3.98×` | `0.000000` |

### Execution Time Comparison
![Execution Time Comparison](screenshots/04_execution_time_graph.png)

### GPU Speedup Comparison
![GPU Speedup Comparison](screenshots/05_speedup_graph.png)

> **Key takeaway:** Device-resident kernel execution achieves up to **34.11×** speedup (`0.021 ms` vs. `0.718 ms` on CPU), whereas including host-to-device and device-to-host PCIe memory transfers increases latency to `0.077–0.181 ms` (`3.98×–9.42×` end-to-end speedup). Keeping model weights and activations on the GPU amortizes transfer overhead across inference batches.

---

## Build & Run

### Prerequisites
- NVIDIA CUDA-capable GPU and driver
- CUDA Toolkit (`nvcc`)
- C++ compiler (MSVC Build Tools on Windows or `g++` on Linux)

### Compile and Execute

```bash
# Verify GPU & compiler
nvidia-smi
nvcc --version

# Compile (adjust -arch=sm_XX for your GPU, e.g., sm_89 for Ada Lovelace, sm_86 for Ampere)
nvcc -O2 -arch=sm_89 neural_network.cu -o neural_network.exe

# Run
./neural_network.exe
```

---

## Project Structure

```text
PGC-05-Neural-Network-Layers-in-CUDA/
├── neural_network.cu                   # Custom CUDA kernels, unit tests, CPU reference, and benchmark
├── README.md                           # Architecture, implementation details, and benchmark analysis
├── .gitignore                          # Ignored compiler and binary artifacts
└── screenshots/                        # Essential setup, execution, and performance chart screenshots
    ├── 01_gpu_and_cuda_setup.jpg
    ├── 02_cuda_kernel_test.png
    ├── 03_neural_network_output.jpg
    ├── 04_execution_time_graph.png
    └── 05_speedup_graph.png
```

---

## Author

**Soumya Surpur**  
KLE Technological University
