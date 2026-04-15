#include <cassert>
#include <cuda_runtime.h>
#include <stdexcept>
#include "transpose_device.cuh"
#include "ErrorCheck.cuh"

/*
 * TODO for all kernels (including naive):
 * Leave a comment above all non-coalesced memory accesses and bank conflicts.
 * Make it clear if the suboptimal access is a read or write. If an access is
 * non-coalesced, specify how many cache lines it touches, and if an access
 * causes bank conflicts, say if its a 2-way bank conflict, 4-way bank
 * conflict, etc.
 *
 * Comment all of your kernels.
 */


/*
 * Each block of the naive transpose handles a 64x64 block of the input matrix,
 * with each thread of the block handling a 1x4 section and each warp handling
 * a 32x4 section.
 *
 * If we split the 64x64 matrix into 32 blocks of shape (32, 4), then we have
 * a block matrix of shape (2 blocks, 16 blocks).
 * Warp 0 handles block (0, 0), warp 1 handles (1, 0), warp 2 handles (0, 1),
 * warp n handles (n % 2, n / 2).
 *
 * This kernel is launched with block shape (64, 16) and grid shape
 * (n / 64, n / 64) where n is the size of the square matrix.
 *
 * You may notice that we suggested in lecture that threads should be able to
 * handle an arbitrary number of elements and that this kernel handles exactly
 * 4 elements per thread. This is OK here because to overwhelm this kernel
 * it would take a 4194304 x 4194304 matrix, which would take ~17.6TB of
 * memory (well beyond what I expect GPUs to have in the next few years).
 */
__global__
void naiveTransposeKernel(const float *input, float *output, int n) {
    // TODO: do not modify code, just comment on suboptimal accesses
    
    const int i = threadIdx.x + 64 * blockIdx.x;
    int j = 4 * threadIdx.y + 64 * blockIdx.y;
    const int end_j = j + 4;
    
    // The suboptimal access comes from the write since memory accesses in a
    // the write are spaced by a factor of n. each thread has a unique i so theres one unique cache line per 
    // thread. So there are 1024 cache lines total.
    // The read is coalesced since for a warp, all threads share the same threadIdx.y.
    for (; j < end_j; j++)
        output[j + n * i] = input[i + n * j];
}

__global__
void shmemTransposeKernel(const float *input, float *output, int n) {
    // TODO: Modify transpose kernel to use shared memory. All global memory
    // reads and writes should be coalesced. Minimize the number of shared
    // memory bank conflicts (0 bank conflicts should be possible using
    // padding). Again, comment on all sub-optimal accesses.

    __shared__ float data[64][65];

    const int i = threadIdx.x + 64 * blockIdx.x;
    int j = 4 * threadIdx.y + 64 * blockIdx.y;

    for (int k = 0; k < 4; k++)
        data[4 * threadIdx.y + k][threadIdx.x] = input[i + n * (j+k)];

    __syncthreads();

    const int new_i = threadIdx.x + 64 * blockIdx.y;
    int new_j = 4 * threadIdx.y + 64 * blockIdx.x;

    for (int k = 0; k < 4; k++) {
        output[new_i + n * (new_j + k)] = data[threadIdx.x][4 * threadIdx.y + k];
    }

}

__global__
void optimalTransposeKernel(const float *input, float *output, int n) {
    // TODO: This should be based off of your shmemTransposeKernel.
    // Use any optimization tricks discussed so far to improve performance.
    // Consider ILP and loop unrolling.


    __shared__ float data[64][65];

    const int i      = threadIdx.x + 64 * blockIdx.x;
    const int j_base = 4 * threadIdx.y + 64 * blockIdx.y;

    // Coalesced global reads: consecutive threads read consecutive elements in the same row of input. Unrolled for ILP; all 4 loads can be
    // issued before waiting on any of them.
    data[4 * threadIdx.y + 0][threadIdx.x] = input[i + n * (j_base + 0)];
    data[4 * threadIdx.y + 1][threadIdx.x] = input[i + n * (j_base + 1)];
    data[4 * threadIdx.y + 2][threadIdx.x] = input[i + n * (j_base + 2)];
    data[4 * threadIdx.y + 3][threadIdx.x] = input[i + n * (j_base + 3)];

    __syncthreads();

    const int new_i      = threadIdx.x + 64 * blockIdx.y;
    const int new_j_base = 4 * threadIdx.y + 64 * blockIdx.x;

    // No bank conflicts due to padding. Unrolled for ILP — all 4 stores
    // can be issued without loop overhead. Coalesced global writes: consecutive threads write to consecutive
    // elements in the same row of output.
    output[new_i + n * (new_j_base + 0)] = data[threadIdx.x][4 * threadIdx.y + 0];
    output[new_i + n * (new_j_base + 1)] = data[threadIdx.x][4 * threadIdx.y + 1];
    output[new_i + n * (new_j_base + 2)] = data[threadIdx.x][4 * threadIdx.y + 2];
    output[new_i + n * (new_j_base + 3)] = data[threadIdx.x][4 * threadIdx.y + 3];
}

void cudaTranspose(
    const float *d_input,
    float *d_output,
    int n,
    TransposeImplementation type)
{
    if (type == NAIVE) {
        dim3 blockSize(64, 16);
        dim3 gridSize(n / 64, n / 64);
        naiveTransposeKernel<<<gridSize, blockSize>>>(d_input, d_output, n);
    }
    else if (type == SHMEM) {
        dim3 blockSize(64, 16);
        dim3 gridSize(n / 64, n / 64);
        shmemTransposeKernel<<<gridSize, blockSize>>>(d_input, d_output, n);
    }
    else if (type == OPTIMAL) {
        dim3 blockSize(64, 16);
        dim3 gridSize(n / 64, n / 64);
        optimalTransposeKernel<<<gridSize, blockSize>>>(d_input, d_output, n);
    }
    // Unknown type
    else {
        throw std::runtime_error("unknown transpose type");
    }
    checkCuda(cudaGetLastError());
}
