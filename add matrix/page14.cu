#include <stdio.h>
#include <cuda.h>

#define N 1024  // Define the size of the matrices

// Kernel Definition
__global__ void MatAdd(float A[N][N], float B[N][N], float C[N][N]) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < N && j < N) {
        C[i][j] = A[i][j] + B[i][j];
    }
}

int main() {
    // Allocate memory for matrices A, B, and C on the host
    float A[N][N], B[N][N], C[N][N];

    // Initialize matrices A and B (omitted for brevity)

    // Allocate memory for matrices A, B, and C on the device
    float (*d_A)[N], (*d_B)[N], (*d_C)[N];
    cudaMalloc((void**)&d_A, N * N * sizeof(float));
    cudaMalloc((void**)&d_B, N * N * sizeof(float));
    cudaMalloc((void**)&d_C, N * N * sizeof(float));

    // Copy matrices A and B from host to device
    cudaMemcpy(d_A, A, N * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, N * N * sizeof(float), cudaMemcpyHostToDevice);

    // Kernel Invocation
    dim3 dimBlock(16, 16);
    dim3 dimGrid((N + dimBlock.x - 1) / dimBlock.x, (N + dimBlock.y - 1) / dimBlock.y);

    MatAdd<<<dimGrid, dimBlock>>>(d_A, d_B, d_C);

    // Copy the result matrix C from device to host
    cudaMemcpy(C, d_C, N * N * sizeof(float), cudaMemcpyDeviceToHost);

    // Free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    // Output the result (omitted for brevity)

    return 0;
}
