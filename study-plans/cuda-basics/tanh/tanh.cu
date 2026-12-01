#include <cuda_runtime.h>
#include <math.h>

__global__ void tanh_kernel(const float* input, float* output, int N) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx < N)
    {
        if (input[idx] >= 0)
            output[idx] = (1 - exp(-2*input[idx])) / (1 + exp(-2 * input[idx]));
        else
            output[idx] = (exp(2*input[idx]) - 1) / (exp(2 * input[idx]) + 1);
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    tanh_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}