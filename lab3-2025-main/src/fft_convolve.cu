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

__global__
void cudaMaximumKernel(cufftComplex *out_data, float *max_abs_val,
    int padded_length) {
    
    int i = threadIdx.x + blockIdx.x * blockDim.x;

    float local_max = 0.0f;
    
    while (i < padded_length) {
        cufftComplex val = out_data[i];
        float abs_val = cuCabsf(val);
        if (abs_val > local_max) {
            local_max = abs_val;
        }

        if (local_max > 0) {
            atomicMax(max_abs_val, local_max);
        }

        i += blockDim.x * gridDim.x;
    }
    
    /* TODO 2: Implement the maximum-finding.

    There are many ways to do this reduction, and some methods
    have much better performance than others. 

    For this section: Please explain your approach to the reduction,
    including why you chose the optimizations you did
    (especially as they relate to GPU hardware).

    You'll likely find the above atomicMax function helpful.
    (CUDA's atomicMax function doesn't work for floating-point values.)
    It's based on two principles:
        1) From Week 2, any atomic function can be implemented using
        atomic compare-and-swap.
        2) One can "represent" floating-point values as integers in
        a way that preserves comparison, if the sign of the two
        values is the same. (see http://stackoverflow.com/questions/
        29596797/can-the-return-value-of-float-as-int-be-used-to-
        compare-float-in-cuda)
    */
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
        
    cudaMaximumKernel<<<blocks, threadsPerBlock>>>(out_data, max_abs_val, padded_length);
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
