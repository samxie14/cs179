#include "blur.cuh"
#include "ErrorCheck.cuh"
#include <cstdio>
#include <cuda_runtime.h>

__device__
void cuda_blur_kernel_convolution(uint raw_data_index, const float* gpu_raw_data,
                                  const float* gpu_blur_v, float* gpu_out_data,
                                  const unsigned int n_frames,
                                  const unsigned int blur_v_size) {
    // TODO: Implement the necessary convolution function that should be
    //       completed for each raw_data_index. Use the CPU implementation in
    //       blur.cpp as a reference.
    float sum = 0.0f;

    if (raw_data_index < blur_v_size) { 
        for (int j = 0; j <= raw_data_index; j++) {
            sum += gpu_raw_data[raw_data_index-j] * gpu_blur_v[j];
        }
    }
    else if (raw_data_index < n_frames){
        for (int j = 0; j < blur_v_size; j++) {
            sum += gpu_raw_data[raw_data_index-j] * gpu_blur_v[j];
        }
    }

    if (raw_data_index < n_frames) {
        gpu_out_data[raw_data_index] = sum;
    }

}

__global__
void cuda_blur_kernel(const float *gpu_raw_data, const float *gpu_blur_v,
                      float *gpu_out_data, int n_frames, int blur_v_size) {
    // TODO: Compute the current raw_data index.
    uint raw_data_index = blockIdx.x * blockDim.x + threadIdx.x;

    // TODO: Update the while loop to handle all indices for this thread.
    //       Remember to advance the index as necessary.
    while (raw_data_index < n_frames) {
        // Do computation for this raw_data index
        cuda_blur_kernel_convolution(raw_data_index, gpu_raw_data,
                                     gpu_blur_v, gpu_out_data,
                                     n_frames, blur_v_size);
        // TODO: Update the raw_data index
        raw_data_index += blockDim.x * gridDim.x;
    }
}


float cuda_call_blur_kernel(const unsigned int blocks,
                            const unsigned int threads_per_block,
                            const float *raw_data,
                            const float *blur_v,
                            float *out_data,
                            const unsigned int n_frames,
                            const unsigned int blur_v_size) {
    // Use the CUDA machinery for recording time
    cudaEvent_t start_gpu, stop_gpu;
    float time_milli = -1;
    checkCuda(cudaEventCreate(&start_gpu));
    checkCuda(cudaEventCreate(&stop_gpu));
    checkCuda(cudaEventRecord(start_gpu));

    // TODO: Allocate GPU memory for the raw input data (either audio file
    //       data or randomly generated data. The data is of type float and
    //       has n_frames elements. Then copy the data in raw_data into the
    //       GPU memory you allocated.
    float* gpu_raw_data;
    checkCuda(cudaMalloc((void **) &gpu_raw_data, n_frames * sizeof(float)));
    checkCuda(cudaMemcpy(gpu_raw_data, raw_data, n_frames * sizeof(float), cudaMemcpyHostToDevice));
    // ALWAYS use checkCuda (or your own error checking function) for every cuda call

    // TODO: Allocate GPU memory for the impulse signal (for now global GPU
    //       memory is fine. The data is of type float and has blur_v_size
    //       elements. Then copy the data in blur_v into the GPU memory you
    //       allocated.
    float* gpu_blur_v;
    checkCuda(cudaMalloc((void **) &gpu_blur_v, blur_v_size * sizeof(float)));
    checkCuda(cudaMemcpy(gpu_blur_v, blur_v, blur_v_size * sizeof(float), cudaMemcpyHostToDevice));

    // TODO: Allocate GPU memory to store the output audio signal after the
    //       convolution. The data is of type float and has n_frames elements.
    //       Initialize the data as necessary.
    float* gpu_out_data;
    checkCuda(cudaMalloc((void **) &gpu_out_data, n_frames * sizeof(float)));
    checkCuda(cudaMemcpy(gpu_out_data, out_data, n_frames * sizeof(float), cudaMemcpyHostToDevice));
    
    // TODO: Appropriately call the kernel function.
    cuda_blur_kernel<<<blocks, threads_per_block>>>(gpu_raw_data, gpu_blur_v, gpu_out_data, n_frames, blur_v_size);

    // Check for errors on kernel call
    // Always include an error check after every kernel call
    checkCuda(cudaGetLastError());

    // TODO: Now that kernel calls have finished, copy the output signal
    //       back from the GPU to host memory. (We store this channel's result
    //       in out_data on the host.)
    checkCuda(cudaMemcpy(out_data, gpu_out_data, n_frames * sizeof(float), cudaMemcpyDeviceToHost));


    // TODO: Now that we have finished our computations on the GPU, free the
    //       GPU resources.
    checkCuda(cudaFree(gpu_raw_data));
    checkCuda(cudaFree(gpu_blur_v));
    checkCuda(cudaFree(gpu_out_data));



    // Stop the recording timer and return the computation time
    checkCuda(cudaEventRecord(stop_gpu));
    checkCuda(cudaEventSynchronize(stop_gpu));
    checkCuda(cudaEventElapsedTime(&time_milli, start_gpu, stop_gpu));
    return time_milli;
}
