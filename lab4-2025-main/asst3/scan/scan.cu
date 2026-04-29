#include <stdio.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <driver_functions.h>

#include <thrust/scan.h>
#include <thrust/device_ptr.h>
#include <thrust/device_malloc.h>
#include <thrust/device_free.h>

#include "CycleTimer.h"

#define THREADS_PER_BLOCK 256

// Shared-memory block scan: each block scans SCAN_ELEMS_PER_BLOCK elements.
// Each thread handles 2 elements. blockSums[blockIdx.x] receives the block total
// (pass nullptr to skip storing block totals, e.g. for the base case).
#define SCAN_BLOCK_THREADS   512
#define SCAN_ELEMS_PER_BLOCK (2 * SCAN_BLOCK_THREADS)

// helper function to round an integer up to the next power of 2
static inline int nextPow2(int n) {
    n--;
    n |= n >> 1;
    n |= n >> 2;
    n |= n >> 4;
    n |= n >> 8;
    n |= n >> 16;
    n++;
    return n;
}

// ---------------------------------------------------------------------------
// Block-level exclusive scan kernel (Blelloch in shared memory).
// Scans `rounded` elements total; out-of-range positions are treated as 0.
// ---------------------------------------------------------------------------
__global__ void kernelScanBlock(int* data, int rounded, int* blockSums) {
    __shared__ int temp[SCAN_ELEMS_PER_BLOCK];

    int tid         = threadIdx.x;
    int blockOffset = blockIdx.x * SCAN_ELEMS_PER_BLOCK;
    int li          = blockOffset + 2 * tid;
    int ri          = blockOffset + 2 * tid + 1;

    temp[2 * tid]     = (li < rounded) ? data[li] : 0;
    temp[2 * tid + 1] = (ri < rounded) ? data[ri] : 0;
    __syncthreads();

    // Upsweep
    for (int stride = 1; stride <= SCAN_BLOCK_THREADS; stride <<= 1) {
        int idx = (tid + 1) * 2 * stride - 1;
        if (idx < SCAN_ELEMS_PER_BLOCK)
            temp[idx] += temp[idx - stride];
        __syncthreads();
    }

    if (tid == 0) {
        if (blockSums)
            blockSums[blockIdx.x] = temp[SCAN_ELEMS_PER_BLOCK - 1];
        temp[SCAN_ELEMS_PER_BLOCK - 1] = 0;
    }
    __syncthreads();

    // Downsweep
    for (int stride = SCAN_BLOCK_THREADS; stride >= 1; stride >>= 1) {
        int idx = (tid + 1) * 2 * stride - 1;
        if (idx < SCAN_ELEMS_PER_BLOCK) {
            int t               = temp[idx - stride];
            temp[idx - stride]  = temp[idx];
            temp[idx]          += t;
        }
        __syncthreads();
    }

    if (li < rounded) data[li] = temp[2 * tid];
    if (ri < rounded) data[ri] = temp[2 * tid + 1];
}

// ---------------------------------------------------------------------------
// Add per-block prefix sums back to each block's elements.
// ---------------------------------------------------------------------------
__global__ void kernelAddBlockSums(int* data, int rounded, int* blockSums) {
    int blockOffset = blockIdx.x * SCAN_ELEMS_PER_BLOCK;
    int prefix      = blockSums[blockIdx.x];
    int li          = blockOffset + 2 * threadIdx.x;
    int ri          = blockOffset + 2 * threadIdx.x + 1;
    if (li < rounded) data[li] += prefix;
    if (ri < rounded) data[ri] += prefix;
}

// ---------------------------------------------------------------------------
// Recursive host function: exclusive scan of `rounded` elements in-place.
// `rounded` must be a power of 2.
// ---------------------------------------------------------------------------
static void scan_recursive(int* data, int rounded) {
    if (rounded <= SCAN_ELEMS_PER_BLOCK) {
        // Single block handles everything
        kernelScanBlock<<<1, SCAN_BLOCK_THREADS>>>(data, rounded, nullptr);
        return;
    }

    int numBlocks = rounded / SCAN_ELEMS_PER_BLOCK;

    int* blockSums;
    cudaMalloc(&blockSums, numBlocks * sizeof(int));

    // Phase 1: scan each block, collect block totals
    kernelScanBlock<<<numBlocks, SCAN_BLOCK_THREADS>>>(data, rounded, blockSums);

    // Phase 2: recursively scan the block totals
    scan_recursive(blockSums, nextPow2(numBlocks));

    // Phase 3: add block prefix sums back
    kernelAddBlockSums<<<numBlocks, SCAN_BLOCK_THREADS>>>(data, rounded, blockSums);

    cudaFree(blockSums);
}

// exclusive_scan --
//
// Implementation of an exclusive scan on global memory array `input`,
// with results placed in global memory `result`.
//
// N is the logical size of the input and output arrays, however
// students can assume that both the start and result arrays we
// allocated with next power-of-two sizes as described by the comments
// in cudaScan().  This is helpful, since your parallel scan
// will likely write to memory locations beyond N, but of course not
// greater than N rounded up to the next power of 2.
//
// Also, as per the comments in cudaScan(), you can implement an
// "in-place" scan, since the timing harness makes a copy of input and
// places it in result
void exclusive_scan(int* input, int N, int* result)
{
    int rounded = nextPow2(N);

    // Zero out any padding elements so they don't pollute the sums
    if (rounded > N)
        cudaMemset(result + N, 0, (rounded - N) * sizeof(int));

    // In-place Blelloch exclusive scan via shared-memory block decomposition
    scan_recursive(result, rounded);
}


//
// cudaScan --
//
// This function is a timing wrapper around the student's
// implementation of scan - it copies the input to the GPU
// and times the invocation of the exclusive_scan() function
// above. Students should not modify it.
double cudaScan(int* inarray, int* end, int* resultarray)
{
    int* device_result;
    int* device_input;
    int N = end - inarray;  

    // This code rounds the arrays provided to exclusive_scan up
    // to a power of 2, but elements after the end of the original
    // input are left uninitialized and not checked for correctness.
    //
    // Student implementations of exclusive_scan may assume an array's
    // allocated length is a power of 2 for simplicity. This will
    // result in extra work on non-power-of-2 inputs, but it's worth
    // the simplicity of a power of two only solution.

    int rounded_length = nextPow2(end - inarray);
    
    cudaMalloc((void **)&device_result, sizeof(int) * rounded_length);
    cudaMalloc((void **)&device_input, sizeof(int) * rounded_length);

    // For convenience, both the input and output vectors on the
    // device are initialized to the input values. This means that
    // students are free to implement an in-place scan on the result
    // vector if desired.  If you do this, you will need to keep this
    // in mind when calling exclusive_scan from find_repeats.
    cudaMemcpy(device_input, inarray, (end - inarray) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(device_result, inarray, (end - inarray) * sizeof(int), cudaMemcpyHostToDevice);

    double startTime = CycleTimer::currentSeconds();

    exclusive_scan(device_input, N, device_result);

    // Wait for completion
    cudaDeviceSynchronize();
    double endTime = CycleTimer::currentSeconds();
       
    cudaMemcpy(resultarray, device_result, (end - inarray) * sizeof(int), cudaMemcpyDeviceToHost);

    double overallDuration = endTime - startTime;
    return overallDuration; 
}


// cudaScanThrust --
//
// Wrapper around the Thrust library's exclusive scan function
// As above in cudaScan(), this function copies the input to the GPU
// and times only the execution of the scan itself.
//
// Students are not expected to produce implementations that achieve
// performance that is competition to the Thrust version, but it is fun to try.
double cudaScanThrust(int* inarray, int* end, int* resultarray) {

    int length = end - inarray;
    thrust::device_ptr<int> d_input = thrust::device_malloc<int>(length);
    thrust::device_ptr<int> d_output = thrust::device_malloc<int>(length);
    
    cudaMemcpy(d_input.get(), inarray, length * sizeof(int), cudaMemcpyHostToDevice);

    double startTime = CycleTimer::currentSeconds();

    thrust::exclusive_scan(d_input, d_input + length, d_output);

    cudaDeviceSynchronize();
    double endTime = CycleTimer::currentSeconds();
   
    cudaMemcpy(resultarray, d_output.get(), length * sizeof(int), cudaMemcpyDeviceToHost);

    thrust::device_free(d_input);
    thrust::device_free(d_output);

    double overallDuration = endTime - startTime; 
    return overallDuration; 
}


// ---------------------------------------------------------------------------
// Kernels for find_repeats
// ---------------------------------------------------------------------------

// Mark positions where input[i] == input[i+1]
__global__ void kernelMarkRepeats(int* input, int* flags, int length) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < length - 1)
        flags[i] = (input[i] == input[i + 1]) ? 1 : 0;
    // flags[length-1] stays 0 (set by cudaMemset)
}

// Scatter: for every position where the original flag was 1, write index i
// to output[scan_pos[i]].
__global__ void kernelGatherRepeats(int* flags, int* scan_pos,
                                    int* output, int length) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < length - 1 && flags[i] == 1)
        output[scan_pos[i]] = i;
}

// find_repeats --
//
// Given an array of integers `device_input`, returns an array of all
// indices `i` for which `device_input[i] == device_input[i+1]`.
//
// Returns the total number of pairs found
int find_repeats(int* device_input, int length, int* device_output) {
    int rounded = nextPow2(length);

    // Allocate flags (original) and scan_pos (to be scanned in-place)
    int* flags;
    int* scan_pos;
    cudaMalloc(&flags,    rounded * sizeof(int));
    cudaMalloc(&scan_pos, rounded * sizeof(int));
    cudaMemset(flags,    0, rounded * sizeof(int));
    cudaMemset(scan_pos, 0, rounded * sizeof(int));

    int numBlocks = (length + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    kernelMarkRepeats<<<numBlocks, THREADS_PER_BLOCK>>>(device_input, flags, length);

    // Copy flags → scan_pos; exclusive_scan will scan scan_pos in-place
    cudaMemcpy(scan_pos, flags, rounded * sizeof(int), cudaMemcpyDeviceToDevice);
    exclusive_scan(flags, rounded, scan_pos);

    // Total repeats = scan_pos[length-1] + flags[length-1]
    int lastFlag, lastScan;
    cudaMemcpy(&lastFlag, flags    + length - 1, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&lastScan, scan_pos + length - 1, sizeof(int), cudaMemcpyDeviceToHost);
    int total = lastScan + lastFlag;

    kernelGatherRepeats<<<numBlocks, THREADS_PER_BLOCK>>>(flags, scan_pos,
                                                          device_output, length);
    cudaDeviceSynchronize();

    cudaFree(flags);
    cudaFree(scan_pos);

    return total;
}


//
// cudaFindRepeats --
//
// Timing wrapper around find_repeats. You should not modify this function.
double cudaFindRepeats(int *input, int length, int *output, int *output_length) {

    int *device_input;
    int *device_output;
    int rounded_length = nextPow2(length);
    
    cudaMalloc((void **)&device_input, rounded_length * sizeof(int));
    cudaMalloc((void **)&device_output, rounded_length * sizeof(int));
    cudaMemcpy(device_input, input, length * sizeof(int), cudaMemcpyHostToDevice);

    cudaDeviceSynchronize();
    double startTime = CycleTimer::currentSeconds();
    
    int result = find_repeats(device_input, length, device_output);

    cudaDeviceSynchronize();
    double endTime = CycleTimer::currentSeconds();

    // set output count and results array
    *output_length = result;
    cudaMemcpy(output, device_output, length * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(device_input);
    cudaFree(device_output);

    float duration = endTime - startTime; 
    return duration;
}



void printCudaInfo()
{
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    printf("---------------------------------------------------------\n");
    printf("Found %d CUDA devices\n", deviceCount);

    for (int i=0; i<deviceCount; i++)
    {
        cudaDeviceProp deviceProps;
        cudaGetDeviceProperties(&deviceProps, i);
        printf("Device %d: %s\n", i, deviceProps.name);
        printf("   SMs:        %d\n", deviceProps.multiProcessorCount);
        printf("   Global mem: %.0f MB\n",
               static_cast<float>(deviceProps.totalGlobalMem) / (1024 * 1024));
        printf("   CUDA Cap:   %d.%d\n", deviceProps.major, deviceProps.minor);
    }
    printf("---------------------------------------------------------\n"); 
}
