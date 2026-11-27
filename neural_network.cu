// Experiment 5: Neural Network Layers in CUDA
// Forward-pass implementation of a 2-layer MLP (Linear + ReLU -> Linear + Sigmoid)
// with kernel-level unit verification and CPU vs. GPU timing analysis.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

#define CHECK_CUDA(expr)                                                     \
    do {                                                                     \
        cudaError_t status = (expr);                                         \
        if (status != cudaSuccess) {                                         \
            std::cerr << "[CUDA Error] " << __FILE__ << ":" << __LINE__      \
                      << " -> " << cudaGetErrorString(status) << "\n";       \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

namespace config {
constexpr int kBatchSize = 256;
constexpr int kInputDim = 128;
constexpr int kHiddenDim = 64;
constexpr int kOutputDim = 10;
constexpr int kBenchmarkRuns = 20;
constexpr int kBlockDim2D = 16;
constexpr int kThreads1D = 256;
constexpr float kTolerance = 1e-4f;
}  // namespace config

// Computes C = A * B + bias, where A is (M x K), B is (K x N), bias is (N).
__global__ void linearLayerKernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M,
    int N,
    int K)
{
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = acc + bias[col];
    }
}

// Element-wise ReLU activation: x -> max(0, x)
__global__ void reluActivationKernel(float* data, int totalElements)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < totalElements) {
        data[idx] = fmaxf(0.0f, data[idx]);
    }
}

// Element-wise Sigmoid activation: x -> 1 / (1 + exp(-x))
__global__ void sigmoidActivationKernel(float* data, int totalElements)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < totalElements) {
        data[idx] = 1.0f / (1.0f + expf(-data[idx]));
    }
}

// --- CPU Reference Implementation ---

void cpuLinearLayer(
    const std::vector<float>& A,
    const std::vector<float>& B,
    const std::vector<float>& bias,
    std::vector<float>& C,
    int M,
    int N,
    int K)
{
    for (int r = 0; r < M; ++r) {
        for (int c = 0; c < N; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += A[r * K + k] * B[k * N + c];
            }
            C[r * N + c] = acc + bias[c];
        }
    }
}

void cpuRelu(std::vector<float>& data)
{
    for (float& val : data) {
        val = std::max(0.0f, val);
    }
}

void cpuSigmoid(std::vector<float>& data)
{
    for (float& val : data) {
        val = 1.0f / (1.0f + std::exp(-val));
    }
}

void runForwardCpu(
    const std::vector<float>& X,
    const std::vector<float>& W1,
    const std::vector<float>& b1,
    const std::vector<float>& W2,
    const std::vector<float>& b2,
    std::vector<float>& out)
{
    std::vector<float> hidden(config::kBatchSize * config::kHiddenDim);
    cpuLinearLayer(X, W1, b1, hidden, config::kBatchSize, config::kHiddenDim, config::kInputDim);
    cpuRelu(hidden);

    out.resize(config::kBatchSize * config::kOutputDim);
    cpuLinearLayer(hidden, W2, b2, out, config::kBatchSize, config::kOutputDim, config::kHiddenDim);
    cpuSigmoid(out);
}

// --- GPU Helpers & Forward Pass ---

float* allocDeviceBuffer(size_t elementCount)
{
    float* ptr = nullptr;
    CHECK_CUDA(cudaMalloc(&ptr, elementCount * sizeof(float)));
    return ptr;
}

void copyToDevice(float* dst, const std::vector<float>& src)
{
    CHECK_CUDA(cudaMemcpy(dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice));
}

void copyToHost(std::vector<float>& dst, const float* src)
{
    CHECK_CUDA(cudaMemcpy(dst.data(), src, dst.size() * sizeof(float), cudaMemcpyDeviceToHost));
}

void runForwardGpu(
    const float* dX,
    const float* dW1,
    const float* db1,
    float* dHidden,
    const float* dW2,
    const float* db2,
    float* dOut)
{
    const dim3 block2D(config::kBlockDim2D, config::kBlockDim2D);

    // Layer 1: Z1 = X * W1 + b1, followed by ReLU
    const dim3 gridLayer1(
        (config::kHiddenDim + block2D.x - 1) / block2D.x,
        (config::kBatchSize + block2D.y - 1) / block2D.y);
    linearLayerKernel<<<gridLayer1, block2D>>>(
        dX, dW1, db1, dHidden, config::kBatchSize, config::kHiddenDim, config::kInputDim);

    const int hiddenElements = config::kBatchSize * config::kHiddenDim;
    const int hiddenBlocks = (hiddenElements + config::kThreads1D - 1) / config::kThreads1D;
    reluActivationKernel<<<hiddenBlocks, config::kThreads1D>>>(dHidden, hiddenElements);

    // Layer 2: Z2 = A1 * W2 + b2, followed by Sigmoid
    const dim3 gridLayer2(
        (config::kOutputDim + block2D.x - 1) / block2D.x,
        (config::kBatchSize + block2D.y - 1) / block2D.y);
    linearLayerKernel<<<gridLayer2, block2D>>>(
        dHidden, dW2, db2, dOut, config::kBatchSize, config::kOutputDim, config::kHiddenDim);

    const int outElements = config::kBatchSize * config::kOutputDim;
    const int outBlocks = (outElements + config::kThreads1D - 1) / config::kThreads1D;
    sigmoidActivationKernel<<<outBlocks, config::kThreads1D>>>(dOut, outElements);

    CHECK_CUDA(cudaGetLastError());
}

// --- Kernel Unit Tests ---

bool approxEqual(float a, float b, float eps = 1e-5f)
{
    return std::fabs(a - b) <= eps;
}

bool verifyLinearKernel()
{
    const std::vector<float> hA = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> hB = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> hBias = {1.0f, -1.0f};
    std::vector<float> hC(4, 0.0f);

    float* dA = allocDeviceBuffer(hA.size());
    float* dB = allocDeviceBuffer(hB.size());
    float* dBias = allocDeviceBuffer(hBias.size());
    float* dC = allocDeviceBuffer(hC.size());

    copyToDevice(dA, hA);
    copyToDevice(dB, hB);
    copyToDevice(dBias, hBias);

    linearLayerKernel<<<dim3(1, 1), dim3(16, 16)>>>(dA, dB, dBias, dC, 2, 2, 3);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    copyToHost(hC, dC);

    const bool passed = approxEqual(hC[0], 23.0f) && approxEqual(hC[1], 27.0f) &&
                        approxEqual(hC[2], 50.0f) && approxEqual(hC[3], 63.0f);

    CHECK_CUDA(cudaFree(dA));
    CHECK_CUDA(cudaFree(dB));
    CHECK_CUDA(cudaFree(dBias));
    CHECK_CUDA(cudaFree(dC));
    return passed;
}

bool verifyReluKernel()
{
    std::vector<float> hostVals = {-2.0f, 0.0f, 3.0f, -4.0f, 5.0f};
    const int count = static_cast<int>(hostVals.size());
    float* devVals = allocDeviceBuffer(hostVals.size());

    copyToDevice(devVals, hostVals);

    const int blocks = (count + config::kThreads1D - 1) / config::kThreads1D;
    reluActivationKernel<<<blocks, config::kThreads1D>>>(devVals, count);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    copyToHost(hostVals, devVals);
    CHECK_CUDA(cudaFree(devVals));

    return approxEqual(hostVals[0], 0.0f) && approxEqual(hostVals[1], 0.0f) &&
           approxEqual(hostVals[2], 3.0f) && approxEqual(hostVals[3], 0.0f) &&
           approxEqual(hostVals[4], 5.0f);
}

bool verifySigmoidKernel()
{
    std::vector<float> hostVals = {-2.0f, 0.0f, 2.0f};
    const int count = static_cast<int>(hostVals.size());
    float* devVals = allocDeviceBuffer(hostVals.size());

    copyToDevice(devVals, hostVals);

    const int blocks = (count + config::kThreads1D - 1) / config::kThreads1D;
    sigmoidActivationKernel<<<blocks, config::kThreads1D>>>(devVals, count);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    copyToHost(hostVals, devVals);
    CHECK_CUDA(cudaFree(devVals));

    return approxEqual(hostVals[0], 1.0f / (1.0f + std::exp(2.0f))) &&
           approxEqual(hostVals[1], 0.5f) &&
           approxEqual(hostVals[2], 1.0f / (1.0f + std::exp(-2.0f)));
}

int main()
{
    int gpuCount = 0;
    CHECK_CUDA(cudaGetDeviceCount(&gpuCount));
    if (gpuCount == 0) {
        std::cerr << "Error: No CUDA-capable GPU detected.\n";
        return EXIT_FAILURE;
    }

    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp deviceProp{};
    CHECK_CUDA(cudaGetDeviceProperties(&deviceProp, 0));

    std::cout << "====================================================\n";
    std::cout << "  PGC-05: Neural Network Layers in CUDA\n";
    std::cout << "  Device: " << deviceProp.name << "\n";
    std::cout << "====================================================\n\n";

    std::cout << "[1/3] Running kernel unit tests...\n";
    const bool linearOk = verifyLinearKernel();
    const bool reluOk = verifyReluKernel();
    const bool sigmoidOk = verifySigmoidKernel();

    std::cout << "  - Linear (MatMul + Bias): " << (linearOk ? "PASSED" : "FAILED") << "\n";
    std::cout << "  - ReLU Activation:        " << (reluOk ? "PASSED" : "FAILED") << "\n";
    std::cout << "  - Sigmoid Activation:     " << (sigmoidOk ? "PASSED" : "FAILED") << "\n\n";

    if (!(linearOk && reluOk && sigmoidOk)) {
        std::cerr << "Kernel verification failed. Aborting benchmark.\n";
        return EXIT_FAILURE;
    }

    // Deterministic synthetic data so CPU and GPU evaluate identical tensors.
    std::vector<float> X(config::kBatchSize * config::kInputDim);
    std::vector<float> W1(config::kInputDim * config::kHiddenDim);
    std::vector<float> b1(config::kHiddenDim);
    std::vector<float> W2(config::kHiddenDim * config::kOutputDim);
    std::vector<float> b2(config::kOutputDim);

    for (size_t i = 0; i < X.size(); ++i) {
        X[i] = 0.5f * std::sin(static_cast<float>(i) * 0.013f);
    }
    for (size_t i = 0; i < W1.size(); ++i) {
        W1[i] = 0.08f * std::cos(static_cast<float>(i) * 0.017f);
    }
    for (size_t i = 0; i < b1.size(); ++i) {
        b1[i] = 0.01f * static_cast<float>(i % 7);
    }
    for (size_t i = 0; i < W2.size(); ++i) {
        W2[i] = 0.10f * std::sin(static_cast<float>(i) * 0.019f);
    }
    for (size_t i = 0; i < b2.size(); ++i) {
        b2[i] = 0.02f * static_cast<float>(i % 5);
    }

    // CPU benchmark
    std::cout << "[2/3] Benchmarking CPU forward pass...\n";
    std::vector<float> cpuOut(config::kBatchSize * config::kOutputDim);
    const auto cpuStart = std::chrono::steady_clock::now();
    for (int i = 0; i < config::kBenchmarkRuns; ++i) {
        runForwardCpu(X, W1, b1, W2, b2, cpuOut);
    }
    const auto cpuEnd = std::chrono::steady_clock::now();
    const double cpuAvgMs =
        std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count() / config::kBenchmarkRuns;

    // GPU allocation and initial H2D transfer
    std::cout << "[3/3] Benchmarking GPU forward pass (kernel-only & end-to-end)...\n\n";
    float* dX = allocDeviceBuffer(X.size());
    float* dW1 = allocDeviceBuffer(W1.size());
    float* db1 = allocDeviceBuffer(b1.size());
    float* dHidden = allocDeviceBuffer(config::kBatchSize * config::kHiddenDim);
    float* dW2 = allocDeviceBuffer(W2.size());
    float* db2 = allocDeviceBuffer(b2.size());
    float* dOut = allocDeviceBuffer(config::kBatchSize * config::kOutputDim);

    copyToDevice(dX, X);
    copyToDevice(dW1, W1);
    copyToDevice(db1, b1);
    copyToDevice(dW2, W2);
    copyToDevice(db2, b2);

    // Warm-up run
    runForwardGpu(dX, dW1, db1, dHidden, dW2, db2, dOut);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Kernel-only timing via CUDA events
    cudaEvent_t evStart{};
    cudaEvent_t evStop{};
    CHECK_CUDA(cudaEventCreate(&evStart));
    CHECK_CUDA(cudaEventCreate(&evStop));

    CHECK_CUDA(cudaEventRecord(evStart));
    for (int i = 0; i < config::kBenchmarkRuns; ++i) {
        runForwardGpu(dX, dW1, db1, dHidden, dW2, db2, dOut);
    }
    CHECK_CUDA(cudaEventRecord(evStop));
    CHECK_CUDA(cudaEventSynchronize(evStop));

    float gpuKernelTotalMs = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&gpuKernelTotalMs, evStart, evStop));
    const double gpuKernelAvgMs = static_cast<double>(gpuKernelTotalMs) / config::kBenchmarkRuns;

    // End-to-end timing (H2D + kernels + sync + D2H)
    std::vector<float> gpuOut(config::kBatchSize * config::kOutputDim);
    const auto e2eStart = std::chrono::steady_clock::now();
    for (int i = 0; i < config::kBenchmarkRuns; ++i) {
        copyToDevice(dX, X);
        copyToDevice(dW1, W1);
        copyToDevice(db1, b1);
        copyToDevice(dW2, W2);
        copyToDevice(db2, b2);

        runForwardGpu(dX, dW1, db1, dHidden, dW2, db2, dOut);
        CHECK_CUDA(cudaDeviceSynchronize());

        copyToHost(gpuOut, dOut);
    }
    const auto e2eEnd = std::chrono::steady_clock::now();
    const double gpuEndToEndAvgMs =
        std::chrono::duration<double, std::milli>(e2eEnd - e2eStart).count() / config::kBenchmarkRuns;

    // Correctness check against CPU reference
    float maxDiff = 0.0f;
    for (size_t i = 0; i < cpuOut.size(); ++i) {
        maxDiff = std::max(maxDiff, std::fabs(cpuOut[i] - gpuOut[i]));
    }

    const double kernelSpeedup = cpuAvgMs / gpuKernelAvgMs;
    const double endToEndSpeedup = cpuAvgMs / gpuEndToEndAvgMs;

    std::cout << "====================================================\n";
    std::cout << "  BENCHMARK SUMMARY (" << config::kBenchmarkRuns << " runs averaged)\n";
    std::cout << "====================================================\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "CPU average time        : " << cpuAvgMs << " ms\n";
    std::cout << "GPU kernel-only time    : " << gpuKernelAvgMs << " ms\n";
    std::cout << "GPU end-to-end time     : " << gpuEndToEndAvgMs << " ms\n";
    std::cout << "Kernel-only speedup     : " << kernelSpeedup << "x\n";
    std::cout << "End-to-end speedup      : " << endToEndSpeedup << "x\n\n";

    std::cout << "CPU vs GPU max error    : " << maxDiff << "\n";
    std::cout << "Validation status       : "
              << (maxDiff < config::kTolerance ? "PASSED" : "FAILED") << "\n\n";

    std::cout << "Sample output values (first 8 predictions):\n";
    for (int i = 0; i < 8; ++i) {
        std::cout << "  out[" << i << "] = " << gpuOut[i] << "\n";
    }

    CHECK_CUDA(cudaEventDestroy(evStart));
    CHECK_CUDA(cudaEventDestroy(evStop));
    CHECK_CUDA(cudaFree(dX));
    CHECK_CUDA(cudaFree(dW1));
    CHECK_CUDA(cudaFree(db1));
    CHECK_CUDA(cudaFree(dHidden));
    CHECK_CUDA(cudaFree(dW2));
    CHECK_CUDA(cudaFree(db2));
    CHECK_CUDA(cudaFree(dOut));
    CHECK_CUDA(cudaDeviceReset());

    std::cout << "\nCompleted successfully.\n";
    return EXIT_SUCCESS;
}
