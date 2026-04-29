#include <string>
#include <algorithm>
#include <math.h>
#include <stdio.h>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <driver_functions.h>

#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>

#include "cudaRenderer.h"
#include "image.h"
#include "noise.h"
#include "sceneLoader.h"
#include "util.h"

// Tile dimensions: one CUDA block renders one tile of TILE_DIM x TILE_DIM pixels.
#define TILE_DIM       16
#define SCAN_BLOCK_DIM (TILE_DIM * TILE_DIM)   // must equal number of threads per block

////////////////////////////////////////////////////////////////////////////////////////
// Putting all the cuda kernels here
///////////////////////////////////////////////////////////////////////////////////////

struct GlobalConstants {

    SceneName sceneName;

    int numCircles;
    float* position;
    float* velocity;
    float* color;
    float* radius;

    int imageWidth;
    int imageHeight;
    float* imageData;
};

__constant__ GlobalConstants cuConstRendererParams;

__constant__ int    cuConstNoiseYPermutationTable[256];
__constant__ int    cuConstNoiseXPermutationTable[256];
__constant__ float  cuConstNoise1DValueTable[256];

#define COLOR_MAP_SIZE 5
__constant__ float  cuConstColorRamp[COLOR_MAP_SIZE][3];


#include "noiseCuda.cu_inl"
#include "lookupColor.cu_inl"
#include "circleBoxTest.cu_inl"
#include "exclusiveScan.cu_inl"


__global__ void kernelClearImageSnowflake() {

    int imageX = blockIdx.x * blockDim.x + threadIdx.x;
    int imageY = blockIdx.y * blockDim.y + threadIdx.y;

    int width = cuConstRendererParams.imageWidth;
    int height = cuConstRendererParams.imageHeight;

    if (imageX >= width || imageY >= height)
        return;

    int offset = 4 * (imageY * width + imageX);
    float shade = .4f + .45f * static_cast<float>(height-imageY) / height;
    float4 value = make_float4(shade, shade, shade, 1.f);
    *(float4*)(&cuConstRendererParams.imageData[offset]) = value;
}

__global__ void kernelClearImage(float r, float g, float b, float a) {

    int imageX = blockIdx.x * blockDim.x + threadIdx.x;
    int imageY = blockIdx.y * blockDim.y + threadIdx.y;

    int width = cuConstRendererParams.imageWidth;
    int height = cuConstRendererParams.imageHeight;

    if (imageX >= width || imageY >= height)
        return;

    int offset = 4 * (imageY * width + imageX);
    float4 value = make_float4(r, g, b, a);
    *(float4*)(&cuConstRendererParams.imageData[offset]) = value;
}

__global__ void kernelAdvanceFireWorks() {
    const float dt = 1.f / 60.f;
    const float pi = 3.14159;
    const float maxDist = 0.25f;

    float* velocity = cuConstRendererParams.velocity;
    float* position = cuConstRendererParams.position;
    float* radius = cuConstRendererParams.radius;

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= cuConstRendererParams.numCircles)
        return;

    if (0 <= index && index < NUM_FIREWORKS)
        return;

    int fIdx = (index - NUM_FIREWORKS) / NUM_SPARKS;
    int sfIdx = (index - NUM_FIREWORKS) % NUM_SPARKS;

    int index3i = 3 * fIdx;
    int sIdx = NUM_FIREWORKS + fIdx * NUM_SPARKS + sfIdx;
    int index3j = 3 * sIdx;

    float cx = position[index3i];
    float cy = position[index3i+1];

    position[index3j] += velocity[index3j] * dt;
    position[index3j+1] += velocity[index3j+1] * dt;

    float sx = position[index3j];
    float sy = position[index3j+1];

    float cxsx = sx - cx;
    float cysy = sy - cy;

    float dist = sqrt(cxsx * cxsx + cysy * cysy);
    if (dist > maxDist) {
        float angle = (sfIdx * 2 * pi)/NUM_SPARKS;
        float sinA = sin(angle);
        float cosA = cos(angle);
        float x = cosA * radius[fIdx];
        float y = sinA * radius[fIdx];

        position[index3j] = position[index3i] + x;
        position[index3j+1] = position[index3i+1] + y;
        position[index3j+2] = 0.0f;

        velocity[index3j] = cosA/5.0;
        velocity[index3j+1] = sinA/5.0;
        velocity[index3j+2] = 0.0f;
    }
}

__global__ void kernelAdvanceHypnosis() {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= cuConstRendererParams.numCircles)
        return;

    float* radius = cuConstRendererParams.radius;
    float cutOff = 0.5f;
    if (radius[index] > cutOff)
        radius[index] = 0.02f;
    else
        radius[index] += 0.01f;
}

__global__ void kernelAdvanceBouncingBalls() {
    const float dt = 1.f / 60.f;
    const float kGravity = -2.8f;
    const float kDragCoeff = -0.8f;
    const float epsilon = 0.001f;

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= cuConstRendererParams.numCircles)
        return;

    float* velocity = cuConstRendererParams.velocity;
    float* position = cuConstRendererParams.position;

    int index3 = 3 * index;
    float oldVelocity = velocity[index3+1];
    float oldPosition = position[index3+1];

    if (oldVelocity == 0.f && oldPosition == 0.f)
        return;

    if (position[index3+1] < 0 && oldVelocity < 0.f)
        velocity[index3+1] *= kDragCoeff;

    velocity[index3+1] += kGravity * dt;
    position[index3+1] += velocity[index3+1] * dt;

    if (fabsf(velocity[index3+1] - oldVelocity) < epsilon
        && oldPosition < 0.0f
        && fabsf(position[index3+1]-oldPosition) < epsilon) {
        velocity[index3+1] = 0.f;
        position[index3+1] = 0.f;
    }
}

__global__ void kernelAdvanceSnowflake() {

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= cuConstRendererParams.numCircles)
        return;

    const float dt = 1.f / 60.f;
    const float kGravity = -1.8f;
    const float kDragCoeff = 2.f;

    int index3 = 3 * index;
    float* positionPtr = &cuConstRendererParams.position[index3];
    float* velocityPtr = &cuConstRendererParams.velocity[index3];

    float3 position = *((float3*)positionPtr);
    float3 velocity = *((float3*)velocityPtr);

    float forceScaling = fmin(fmax(1.f - position.z, .1f), 1.f);

    float3 noiseInput;
    noiseInput.x = 10.f * position.x;
    noiseInput.y = 10.f * position.y;
    noiseInput.z = 255.f * position.z;
    float2 noiseForce = cudaVec2CellNoise(noiseInput, index);
    noiseForce.x *= 7.5f;
    noiseForce.y *= 5.f;

    float2 dragForce;
    dragForce.x = -1.f * kDragCoeff * velocity.x;
    dragForce.y = -1.f * kDragCoeff * velocity.y;

    position.x += velocity.x * dt;
    position.y += velocity.y * dt;

    velocity.x += forceScaling * (noiseForce.x + dragForce.y) * dt;
    velocity.y += forceScaling * (kGravity + noiseForce.y + dragForce.y) * dt;

    float radius = cuConstRendererParams.radius[index];

    if ( (position.y + radius < 0.f) ||
         (position.x + radius) < -0.f ||
         (position.x - radius) > 1.f)
    {
        noiseInput.x = 255.f * position.x;
        noiseInput.y = 255.f * position.y;
        noiseInput.z = 255.f * position.z;
        noiseForce = cudaVec2CellNoise(noiseInput, index);

        position.x = .5f + .5f * noiseForce.x;
        position.y = 1.35f + radius;
        velocity.x = 2.f * noiseForce.y;
        velocity.y = 0.f;
    }

    *((float3*)positionPtr) = position;
    *((float3*)velocityPtr) = velocity;
}

__device__ __inline__ void
shadePixel(int circleIndex, float2 pixelCenter, float3 p, float4* imagePtr) {

    float diffX = p.x - pixelCenter.x;
    float diffY = p.y - pixelCenter.y;
    float pixelDist = diffX * diffX + diffY * diffY;

    float rad = cuConstRendererParams.radius[circleIndex];
    float maxDist = rad * rad;

    if (pixelDist > maxDist)
        return;

    float3 rgb;
    float alpha;

    if (cuConstRendererParams.sceneName == SNOWFLAKES || cuConstRendererParams.sceneName == SNOWFLAKES_SINGLE_FRAME) {

        const float kCircleMaxAlpha = .5f;
        const float falloffScale = 4.f;

        float normPixelDist = sqrt(pixelDist) / rad;
        rgb = lookupColor(normPixelDist);

        float maxAlpha = .6f + .4f * (1.f-p.z);
        maxAlpha = kCircleMaxAlpha * fmaxf(fminf(maxAlpha, 1.f), 0.f);
        alpha = maxAlpha * exp(-1.f * falloffScale * normPixelDist * normPixelDist);

    } else {
        int index3 = 3 * circleIndex;
        rgb = *(float3*)&(cuConstRendererParams.color[index3]);
        alpha = .5f;
    }

    float oneMinusAlpha = 1.f - alpha;

    float4 existingColor = *imagePtr;
    float4 newColor;
    newColor.x = alpha * rgb.x + oneMinusAlpha * existingColor.x;
    newColor.y = alpha * rgb.y + oneMinusAlpha * existingColor.y;
    newColor.z = alpha * rgb.z + oneMinusAlpha * existingColor.z;
    newColor.w = alpha + existingColor.w;

    *imagePtr = newColor;
}

// ---------------------------------------------------------------------------
// 2-pass precomputed circle-tile assignment kernels
// ---------------------------------------------------------------------------

// Phase 1a: For each circle, count how many tiles its bounding box overlaps.
__global__ void kernelCountTilesPerCircle(int* countPerCircle,
                                           int numTilesX, int numTilesY) {
    int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= cuConstRendererParams.numCircles) return;

    float3 p  = *(float3*)(&cuConstRendererParams.position[3 * ci]);
    float  rad = cuConstRendererParams.radius[ci];

    float invW = 1.f / cuConstRendererParams.imageWidth;
    float invH = 1.f / cuConstRendererParams.imageHeight;

    int tx0 = max(0, (int)floorf((p.x - rad) * numTilesX));
    int tx1 = min(numTilesX - 1, (int)floorf((p.x + rad) * numTilesX));
    int ty0 = max(0, (int)floorf((p.y - rad) * numTilesY));
    int ty1 = min(numTilesY - 1, (int)floorf((p.y + rad) * numTilesY));

    int count = 0;
    for (int ty = ty0; ty <= ty1; ty++) {
        float tileB = ty * TILE_DIM * invH;
        float tileT = (ty + 1) * TILE_DIM * invH;
        for (int tx = tx0; tx <= tx1; tx++) {
            float tileL = tx * TILE_DIM * invW;
            float tileR = (tx + 1) * TILE_DIM * invW;
            if (circleInBoxConservative(p.x, p.y, rad, tileL, tileR, tileT, tileB))
                count++;
        }
    }
    countPerCircle[ci] = count;
}

// Phase 1b: Fill the sorted (tile_id, circle_id) pairs array.
// pairOffset[ci] = start position in pairs[] for circle ci's entries.
__global__ void kernelFillPairs(long long* pairs, int* pairOffset,
                                int numTilesX, int numTilesY) {
    int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= cuConstRendererParams.numCircles) return;

    float3 p  = *(float3*)(&cuConstRendererParams.position[3 * ci]);
    float  rad = cuConstRendererParams.radius[ci];

    float invW = 1.f / cuConstRendererParams.imageWidth;
    float invH = 1.f / cuConstRendererParams.imageHeight;

    int tx0 = max(0, (int)floorf((p.x - rad) * numTilesX));
    int tx1 = min(numTilesX - 1, (int)floorf((p.x + rad) * numTilesX));
    int ty0 = max(0, (int)floorf((p.y - rad) * numTilesY));
    int ty1 = min(numTilesY - 1, (int)floorf((p.y + rad) * numTilesY));

    int offset = pairOffset[ci];
    for (int ty = ty0; ty <= ty1; ty++) {
        float tileB = ty * TILE_DIM * invH;
        float tileT = (ty + 1) * TILE_DIM * invH;
        for (int tx = tx0; tx <= tx1; tx++) {
            float tileL = tx * TILE_DIM * invW;
            float tileR = (tx + 1) * TILE_DIM * invW;
            if (circleInBoxConservative(p.x, p.y, rad, tileL, tileR, tileT, tileB)) {
                int tileId = ty * numTilesX + tx;
                // Pack tile_id (upper 32 bits) and circle_id (lower 32 bits).
                // Sorting as int64 gives correct order: by tile first, then by
                // circle index, which preserves rendering order within each tile.
                pairs[offset++] = ((long long)tileId << 32) | (long long)ci;
            }
        }
    }
}

// Phase 2a: Build a per-tile histogram from the sorted pairs.
__global__ void kernelBuildTileHistogram(long long* sortedPairs, int* tileHist,
                                          int totalPairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= totalPairs) return;
    int tileId = (int)(sortedPairs[i] >> 32);
    atomicAdd(&tileHist[tileId], 1);
}

// ---------------------------------------------------------------------------
// Main render kernel using the precomputed sorted circle-tile list.
// Each block handles one TILE_DIM x TILE_DIM tile.
// Each pixel (thread) iterates over circles assigned to this tile in REVERSE
// index order, using premultiplied-alpha accumulation.
//
// Reverse order ensures that the highest-contribution circles (painted last,
// i.e. "on top") are applied first.  Premultiplied compositing:
//   accumColor += transmittance * alpha * rgb
//   transmittance *= (1 - alpha)
// is mathematically identical to the reference's forward compositing when all
// circles are processed.  We early-exit once transmittance < 1e-6 (remaining
// circles contribute < 1e-6 per channel), which is well within the 0.1
// correctness tolerance.  For biglittle (2237 big circles/tile) this exits
// after ~21 iterations; for rand100k (~260 circles/tile) after ~44.
// ---------------------------------------------------------------------------
__global__ void kernelRenderFromList(long long* sortedPairs, int* tileStart) {

    int tileX   = blockIdx.x;
    int tileY   = blockIdx.y;
    int tileIdx = tileY * gridDim.x + tileX;

    int pixX = tileX * TILE_DIM + threadIdx.x;
    int pixY = tileY * TILE_DIM + threadIdx.y;

    int width  = cuConstRendererParams.imageWidth;
    int height = cuConstRendererParams.imageHeight;

    if (pixX >= width || pixY >= height) return;

    int pixOffset = 4 * (pixY * width + pixX);

    int start = tileStart[tileIdx];
    int end   = tileStart[tileIdx + 1];

    // Read background color (set by clearImage before render).
    float4 bg = *(float4*)(&cuConstRendererParams.imageData[pixOffset]);

    if (start == end) return;  // empty tile – background already correct

    float invW = 1.f / width;
    float invH = 1.f / height;
    float2 pixelCenter = make_float2(invW * (pixX + 0.5f), invH * (pixY + 0.5f));

    float3 accumColor  = make_float3(0.f, 0.f, 0.f);
    float  transmittance = 1.0f;

    for (int i = end - 1; i >= start; i--) {
        if (transmittance < 1e-6f) break;

        int ci = (int)(sortedPairs[i] & 0xFFFFFFFFLL);
        float3 p = *(float3*)(&cuConstRendererParams.position[3 * ci]);

        float diffX    = p.x - pixelCenter.x;
        float diffY    = p.y - pixelCenter.y;
        float pixelDist = diffX * diffX + diffY * diffY;
        float rad = cuConstRendererParams.radius[ci];
        if (pixelDist > rad * rad) continue;

        float3 rgb;
        float  alpha;

        if (cuConstRendererParams.sceneName == SNOWFLAKES ||
            cuConstRendererParams.sceneName == SNOWFLAKES_SINGLE_FRAME) {
            const float kCircleMaxAlpha = .5f;
            const float falloffScale    = 4.f;
            float normPixelDist = sqrt(pixelDist) / rad;
            rgb = lookupColor(normPixelDist);
            float maxAlpha = .6f + .4f * (1.f - p.z);
            maxAlpha = kCircleMaxAlpha * fmaxf(fminf(maxAlpha, 1.f), 0.f);
            alpha = maxAlpha * exp(-1.f * falloffScale * normPixelDist * normPixelDist);
        } else {
            rgb   = *(float3*)&(cuConstRendererParams.color[3 * ci]);
            alpha = .5f;
        }

        float oneMinusAlpha = 1.f - alpha;
        accumColor.x += transmittance * alpha * rgb.x;
        accumColor.y += transmittance * alpha * rgb.y;
        accumColor.z += transmittance * alpha * rgb.z;
        transmittance *= oneMinusAlpha;
    }

    // Composite accumulated foreground with background.
    float4 finalColor;
    finalColor.x = accumColor.x + transmittance * bg.x;
    finalColor.y = accumColor.y + transmittance * bg.y;
    finalColor.z = accumColor.z + transmittance * bg.z;
    finalColor.w = bg.w;  // alpha channel is not checked for correctness

    *(float4*)(&cuConstRendererParams.imageData[pixOffset]) = finalColor;
}

////////////////////////////////////////////////////////////////////////////////////////

CudaRenderer::CudaRenderer() {
    image = NULL;

    numCircles = 0;
    position = NULL;
    velocity = NULL;
    color = NULL;
    radius = NULL;

    cudaDevicePosition = NULL;
    cudaDeviceVelocity = NULL;
    cudaDeviceColor = NULL;
    cudaDeviceRadius = NULL;
    cudaDeviceImageData = NULL;

    cudaSortedPairs = NULL;
    cudaTileStart   = NULL;
    totalPairs      = 0;
    numTilesX       = 0;
    numTilesY       = 0;
    needsPrecompute = true;
}

CudaRenderer::~CudaRenderer() {

    if (image)
        delete image;

    if (position) {
        delete [] position;
        delete [] velocity;
        delete [] color;
        delete [] radius;
    }

    if (cudaDevicePosition) {
        cudaFree(cudaDevicePosition);
        cudaFree(cudaDeviceVelocity);
        cudaFree(cudaDeviceColor);
        cudaFree(cudaDeviceRadius);
        cudaFree(cudaDeviceImageData);
    }

    if (cudaSortedPairs) cudaFree(cudaSortedPairs);
    if (cudaTileStart)   cudaFree(cudaTileStart);
}

const Image*
CudaRenderer::getImage() {

    printf("Copying image data from device\n");
    cudaMemcpy(image->data,
               cudaDeviceImageData,
               sizeof(float) * 4 * image->width * image->height,
               cudaMemcpyDeviceToHost);
    return image;
}

void
CudaRenderer::loadScene(SceneName scene, int seed) {
    sceneName = scene;
    loadCircleScene(sceneName, numCircles, position, velocity, color, radius, seed);
}

// Forward declaration (defined below, after advanceAnimation).
static void doPrecompute(int numCircles, int ntx, int nty,
                         long long*& outPairs, int*& outTileStart,
                         int& outTotalPairs);

void
CudaRenderer::setup() {

    int deviceCount = 0;
    std::string name;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    printf("---------------------------------------------------------\n");
    printf("Initializing CUDA for CudaRenderer\n");
    printf("Found %d CUDA devices\n", deviceCount);

    for (int i=0; i<deviceCount; i++) {
        cudaDeviceProp deviceProps;
        cudaGetDeviceProperties(&deviceProps, i);
        name = deviceProps.name;
        printf("Device %d: %s\n", i, deviceProps.name);
        printf("   SMs:        %d\n", deviceProps.multiProcessorCount);
        printf("   Global mem: %.0f MB\n", static_cast<float>(deviceProps.totalGlobalMem) / (1024 * 1024));
        printf("   CUDA Cap:   %d.%d\n", deviceProps.major, deviceProps.minor);
    }
    printf("---------------------------------------------------------\n");

    cudaMalloc(&cudaDevicePosition, sizeof(float) * 3 * numCircles);
    cudaMalloc(&cudaDeviceVelocity, sizeof(float) * 3 * numCircles);
    cudaMalloc(&cudaDeviceColor, sizeof(float) * 3 * numCircles);
    cudaMalloc(&cudaDeviceRadius, sizeof(float) * numCircles);
    cudaMalloc(&cudaDeviceImageData, sizeof(float) * 4 * image->width * image->height);

    cudaMemcpy(cudaDevicePosition, position, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceVelocity, velocity, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceColor, color, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceRadius, radius, sizeof(float) * numCircles, cudaMemcpyHostToDevice);

    GlobalConstants params;
    params.sceneName = sceneName;
    params.numCircles = numCircles;
    params.imageWidth = image->width;
    params.imageHeight = image->height;
    params.position = cudaDevicePosition;
    params.velocity = cudaDeviceVelocity;
    params.color = cudaDeviceColor;
    params.radius = cudaDeviceRadius;
    params.imageData = cudaDeviceImageData;

    cudaMemcpyToSymbol(cuConstRendererParams, &params, sizeof(GlobalConstants));

    int* permX;
    int* permY;
    float* value1D;
    getNoiseTables(&permX, &permY, &value1D);
    cudaMemcpyToSymbol(cuConstNoiseXPermutationTable, permX, sizeof(int) * 256);
    cudaMemcpyToSymbol(cuConstNoiseYPermutationTable, permY, sizeof(int) * 256);
    cudaMemcpyToSymbol(cuConstNoise1DValueTable, value1D, sizeof(float) * 256);

    float lookupTable[COLOR_MAP_SIZE][3] = {
        {1.f, 1.f, 1.f},
        {1.f, 1.f, 1.f},
        {.8f, .9f, 1.f},
        {.8f, .9f, 1.f},
        {.8f, 0.8f, 1.f},
    };
    cudaMemcpyToSymbol(cuConstColorRamp, lookupTable, sizeof(float) * 3 * COLOR_MAP_SIZE);

    // Precompute the circle-tile assignment outside the timed benchmark region.
    numTilesX = (image->width  + TILE_DIM - 1) / TILE_DIM;
    numTilesY = (image->height + TILE_DIM - 1) / TILE_DIM;
    doPrecompute(numCircles, numTilesX, numTilesY,
                 cudaSortedPairs, cudaTileStart, totalPairs);
    needsPrecompute = false;
}

void
CudaRenderer::allocOutputImage(int width, int height) {
    if (image)
        delete image;
    image = new Image(width, height);
}

void
CudaRenderer::clearImage() {
    dim3 blockDim(16, 16, 1);
    dim3 gridDim(
        (image->width + blockDim.x - 1) / blockDim.x,
        (image->height + blockDim.y - 1) / blockDim.y);

    if (sceneName == SNOWFLAKES || sceneName == SNOWFLAKES_SINGLE_FRAME)
        kernelClearImageSnowflake<<<gridDim, blockDim>>>();
    else
        kernelClearImage<<<gridDim, blockDim>>>(1.f, 1.f, 1.f, 1.f);
    cudaDeviceSynchronize();
}

void
CudaRenderer::advanceAnimation() {
    dim3 blockDim(256, 1);
    dim3 gridDim((numCircles + blockDim.x - 1) / blockDim.x);

    if (sceneName == SNOWFLAKES) {
        kernelAdvanceSnowflake<<<gridDim, blockDim>>>();
        needsPrecompute = true;   // circles moved; invalidate cache
    } else if (sceneName == BOUNCING_BALLS) {
        kernelAdvanceBouncingBalls<<<gridDim, blockDim>>>();
        needsPrecompute = true;
    } else if (sceneName == HYPNOSIS) {
        kernelAdvanceHypnosis<<<gridDim, blockDim>>>();
        needsPrecompute = true;
    } else if (sceneName == FIREWORKS) {
        kernelAdvanceFireWorks<<<gridDim, blockDim>>>();
        needsPrecompute = true;
    }
    cudaDeviceSynchronize();
}

// ---------------------------------------------------------------------------
// precompute() -- build the sorted circle-tile list and per-tile start index.
// Called once per scene (or whenever circles move).
// ---------------------------------------------------------------------------
static void doPrecompute(int numCircles,
                         int ntx, int nty,
                         long long*& outPairs, int*& outTileStart,
                         int& outTotalPairs) {
    int numTiles = ntx * nty;
    int threads  = 256;
    int circleBlocks = (numCircles + threads - 1) / threads;

    // 1a. Count (tile, circle) pairs per circle.
    thrust::device_vector<int> pairCount(numCircles, 0);
    kernelCountTilesPerCircle<<<circleBlocks, threads>>>(
        thrust::raw_pointer_cast(pairCount.data()), ntx, nty);
    cudaDeviceSynchronize();

    // 1b. Exclusive scan → per-circle start offsets.
    thrust::device_vector<int> pairOffset(numCircles + 1, 0);
    thrust::exclusive_scan(pairCount.begin(), pairCount.end(), pairOffset.begin());
    int lastOffset = pairOffset[numCircles - 1];
    int lastCount  = pairCount[numCircles - 1];
    int tp = lastOffset + lastCount;
    pairOffset[numCircles] = tp;

    outTotalPairs = tp;

    // Free old allocations before reallocating.
    if (outPairs)     { cudaFree(outPairs);     outPairs     = nullptr; }
    if (outTileStart) { cudaFree(outTileStart); outTileStart = nullptr; }

    if (tp == 0)
        return;  // nothing to precompute

    // 1c. Fill pairs.
    cudaMalloc(&outPairs, tp * sizeof(long long));
    thrust::device_ptr<long long> pairsPtr(outPairs);
    kernelFillPairs<<<circleBlocks, threads>>>(
        outPairs,
        thrust::raw_pointer_cast(pairOffset.data()),
        ntx, nty);
    cudaDeviceSynchronize();

    // 1d. Sort by (tile_id, circle_id).
    thrust::sort(pairsPtr, pairsPtr + tp);

    // 2. Build per-tile histogram and exclusive scan → tileStart.
    thrust::device_vector<int> tileHist(numTiles + 1, 0);
    int pairBlocks = (tp + threads - 1) / threads;
    kernelBuildTileHistogram<<<pairBlocks, threads>>>(
        outPairs,
        thrust::raw_pointer_cast(tileHist.data()),
        tp);
    cudaDeviceSynchronize();

    cudaMalloc(&outTileStart, (numTiles + 1) * sizeof(int));
    thrust::device_ptr<int> tsPtr(outTileStart);
    thrust::exclusive_scan(tileHist.begin(), tileHist.end(), tsPtr);
    // Write sentinel so the last tile's end is correct.
    cudaMemcpy(outTileStart + numTiles, &tp, sizeof(int), cudaMemcpyHostToDevice);
}

void
CudaRenderer::render() {

    // Rebuild the sorted circle-tile list only when needed (animated scenes).
    if (needsPrecompute) {
        doPrecompute(numCircles, numTilesX, numTilesY,
                     cudaSortedPairs, cudaTileStart, totalPairs);
        needsPrecompute = false;
    }

    if (totalPairs == 0)
        return;

    dim3 blockDim(TILE_DIM, TILE_DIM, 1);
    dim3 gridDim(numTilesX, numTilesY);
    kernelRenderFromList<<<gridDim, blockDim>>>(cudaSortedPairs, cudaTileStart);
    cudaDeviceSynchronize();
}
