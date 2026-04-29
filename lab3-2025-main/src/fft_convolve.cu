/* CUDA blur
 * Kevin Yuh, 2014 */

#include <cstdio>

#include <cuda_runtime.h>
#include <cufft.h>

#include "fft_convolve.cuh"


/* 
Atomic-max function. You may find it useful for normalization.

Source: 
http://stackoverflow.com/questions/17399119/
cant-we-use-atomic-operations-for-floating-point-variables-in-cuda
*/
__device__ static float atomicMax(float* address, float val)
{
    int* address_as_i = (int*) address;
    int old = *address_as_i, assumed;
    do {
        assumed = old;
        old = ::atomicCAS(address_as_i, assumed,
            __float_as_int(::fmaxf(val, __int_as_float(assumed))));
    } while (assumed != old);
    return __int_as_float(old);
}



__global__
void
cudaProdScaleKernel(const cufftComplex *raw_data, const cufftComplex *impulse_v, 
    cufftComplex *out_data,
    int padded_length) {

    
    
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    while (i < padded_length){
        float a = raw_data[i].x;
        float b = raw_data[i].y;
        float c = impulse_v[i].x;
        float d = impulse_v[i].y;

        float real_prod = (a * c) - (b * d);
        float imag_prod = (a * d) + (b * c);

        float scale = 1.0f / (float)padded_length;
        out_data[i].x = real_prod * scale;
        out_data[i].y = imag_prod * scale;

        i += blockDim.x * gridDim.x;
    }

    
    
    /* TODO: Implement the point-wise multiplication and scaling for the
    FFT'd input and impulse response. 

    Recall that these are complex numbers, so you'll need to use the
    appropriate rule for multiplying them. 

    Also remember to scale by the padded length of the signal
    (see the notes for Question 1).

    As in Assignment 1 and Week 1, remember to make your implementation
    resilient to varying numbers of threads.

    */
}

/* Maximum |x+iy| over out_data, each thread first performs a
    grid-stride loop over global memory and keeps a private running maximum, and stays
    correct when the domain is larger than the total thread count. 
    Those per-thread maxima are written into a dynamically
   sized shared array so the block can cooperatively merge them with a tree reduction
   only __syncthreads() barriers and fast on-chip SRAM traffic are used for the merge, 
   avoiding the serialization and DRAM traffic that would result from atomically 
   updating a single global word once per element. After the tree finishes, lane 0 
   holds this block's maximum and issues exactly one float atomicMax to the device-wide accumulator. 
   The global atomics scale as O(#blocks). */
__global__
void cudaMaximumKernel(cufftComplex *out_data, float *max_abs_val,
    int padded_length) {

    extern __shared__ float s_block_max[];

    float thread_max = 0.0f;
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    while (i < padded_length) {
        thread_max = fmaxf(thread_max, cuCabsf(out_data[i]));
        i += stride;
    }

    s_block_max[threadIdx.x] = thread_max;
    __syncthreads();


    const bool pow2_block = ((blockDim.x & (blockDim.x - 1U)) == 0U);
    if (pow2_block) {
        for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                s_block_max[threadIdx.x] = fmaxf(
                    s_block_max[threadIdx.x],
                    s_block_max[threadIdx.x + s]);
            }
            __syncthreads();
        }
    } else if (threadIdx.x == 0) {
        float block_max = s_block_max[0];
        for (unsigned int t = 1; t < blockDim.x; ++t) {
            block_max = fmaxf(block_max, s_block_max[t]);
        }
        s_block_max[0] = block_max;
    } else {
        /* non-pow2, only thread 0 participates below. */
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        atomicMax(max_abs_val, s_block_max[0]);
    }
}

__global__
void
cudaDivideKernel(cufftComplex *out_data, float *max_abs_val,
    int padded_length) {

    int i = threadIdx.x + blockIdx.x * blockDim.x;

    while (i < padded_length) {
        float divisor = *max_abs_val;

        out_data[i].x /= divisor;
        out_data[i].y /= divisor;

        i += blockDim.x * gridDim.x;
    }
    /* TODO 2: Implement the division kernel. Divide all
    data by the value pointed to by max_abs_val. 

    This kernel should be quite short.
    */

}


void cudaCallProdScaleKernel(const unsigned int blocks,
        const unsigned int threadsPerBlock,
        const cufftComplex *raw_data,
        const cufftComplex *impulse_v,
        cufftComplex *out_data,
        const unsigned int padded_length) {
    cudaProdScaleKernel<<<blocks, threadsPerBlock>>>(raw_data, impulse_v, out_data, padded_length);
        
    /* TODO: Call the element-wise product and scaling kernel. */
}

void cudaCallMaximumKernel(const unsigned int blocks,
        const unsigned int threadsPerBlock,
        cufftComplex *out_data,
        float *max_abs_val,
        const unsigned int padded_length) {
        
    cudaMaximumKernel<<<blocks, threadsPerBlock,
        threadsPerBlock * sizeof(float)>>>(
        out_data, max_abs_val, padded_length);
    /* TODO 2: Call the max-finding kernel. */

}


void cudaCallDivideKernel(const unsigned int blocks,
        const unsigned int threadsPerBlock,
        cufftComplex *out_data,
        float *max_abs_val,
        const unsigned int padded_length) {
        
    cudaDivideKernel<<<blocks, threadsPerBlock>>>(out_data, max_abs_val, padded_length);
            /* TODO 2: Call the division kernel. */
}
