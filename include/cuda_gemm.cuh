// cuda_gemm.cuh
#pragma once
#include <cuda_bf16.h>
#include <cstdio>
#include "common.cuh"
#include <mma.h>
#include <cooperative_groups/memcpy_async.h>
#include <cuda/pipeline>
#include "cublas_v2.h"
#include <algorithm>

using namespace nvcuda;

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err__ = (call);                                        \
        if (err__ != cudaSuccess) {                                        \
            fprintf(stderr, "Errore CUDA %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err__));                            \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)

#define WARP_SIZE 32
#define BIAS 0.1

template <typename T, typename Acc>
__global__ void gemm_naive_kernel(const T* __restrict__ A,const T* __restrict__ B, Acc* __restrict__ C, int M, int N, int K, int Bsize, bool Fusion) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int batch = blockIdx.z * blockDim.z + threadIdx.z;

    if (row < M && col < N && batch < Bsize) {
        Acc acc = 0.0f;
        
        for (int k = 0; k < K; k++) {
            acc += (float)A[static_cast<size_t>(row) * K + k + batch*(M*K)] * (float)B[static_cast<size_t>(k) * N + col + batch*(K*N)];
        }

        if (Fusion){
             C[static_cast<size_t>(row) * N + col + batch*(M*N)] = max(0.0f, acc);
        }else{
            C[static_cast<size_t>(row) * N + col + batch*(M*N)] = acc;
        }
    }
}

template <typename T, typename Acc>
__global__ void gemm_splitk_atomic_kernel(
    const T* __restrict__ A, const T* __restrict__ B, Acc* __restrict__ C, int M, int N, int K, int Bsize, int SplitK){
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    int batch  = blockIdx.z / SplitK;
    int kSplit = blockIdx.z % SplitK;

    if (row >= M || col >= N || batch >= Bsize) return;

    int kPerSplit = (K + SplitK - 1) / SplitK;
    int kStart = kSplit * kPerSplit;
    int kEnd   = min(kStart + kPerSplit, K);
    if (kStart >= kEnd) return;

    Acc acc = 0.0f;
    for (int k = kStart; k < kEnd; k++) {
        acc += (float)A[static_cast<size_t>(row) * K + k + batch*(size_t)(M*K)]
             * (float)B[static_cast<size_t>(k) * N + col + batch*(size_t)(K*N)];
    }

    size_t idx = static_cast<size_t>(row) * N + col + batch*(size_t)(M*N);
    atomicAdd(&C[idx], acc);   
}

template <typename Acc>
__global__ void naiveReLU(Acc *C, int M, int N, int Bsize){

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int batch = blockIdx.z * blockDim.z + threadIdx.z;

    if (row < M && col < N && batch < Bsize) {
        size_t pos = static_cast<size_t>(row) * N + col + static_cast<size_t>(batch)*(M*N);
        C[pos] = max((float)0, (float)C[pos]);
    }
}

template <typename Acc>
__global__ void naiveGeLU(Acc *C, int M, int N, int Bsize){

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int batch = blockIdx.z * blockDim.z + threadIdx.z;

    if (row < M && col < N && batch < Bsize) {
        size_t pos = static_cast<size_t>(row) * N + col + static_cast<size_t>(batch)*(M*N);
        C[pos] = (float)0.5 * C[pos] * (1 + std::tanh(std::sqrt(2/3.141593) * C[pos] + 0.044715 * std::pow(C[pos], 3)));
    }
    
}

template <typename Acc>
__global__ void addBias(Acc *C, int M, int N, int Bsize, Acc bias){
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int batch = blockIdx.z * blockDim.z + threadIdx.z;

    if (row < M && col < N && batch < Bsize) {
        size_t pos = static_cast<size_t>(row) * N + col + static_cast<size_t>(batch)*(M*N);
        C[pos] += bias;
    }
    
}


template <typename T, typename Acc>
double* gemm_cuda_timed(const T* h_A, const T* h_B, Acc* h_C, int M, int N, int K, int Bsize, int n_reps, bool Fusion, bool Epl) {

    size_t bytesA = static_cast<size_t>(M) * K * Bsize * sizeof(T);
    size_t bytesB = static_cast<size_t>(K) * N * Bsize * sizeof(T);
    size_t bytesC = static_cast<size_t>(M) * N * Bsize * sizeof(Acc);

    T *d_A = nullptr, *d_B = nullptr;
    Acc *d_C = nullptr;
    double *times = new double[n_reps*3];

    CUDA_CHECK(cudaMalloc(&d_A, bytesA));
    CUDA_CHECK(cudaMalloc(&d_B, bytesB));
    CUDA_CHECK(cudaMalloc(&d_C, bytesC));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

    dim3 blockDim(16, 16, 1);
    dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
                 (M + blockDim.y - 1) / blockDim.y,
                 (Bsize + blockDim.z - 1) / blockDim.z);

    
    gemm_naive_kernel<T, Acc><<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K, Bsize, Fusion);
    if (Epl){
        addBias<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize, (Acc)0.1);
        naiveReLU<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop, h2dStart, h2dStop, eteStart, eteStop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventCreate(&h2dStart));
    CUDA_CHECK(cudaEventCreate(&h2dStop));
    CUDA_CHECK(cudaEventCreate(&eteStart));
    CUDA_CHECK(cudaEventCreate(&eteStop));

    for (int r = 0; r < n_reps; ++r) {
        CUDA_CHECK(cudaEventRecord(eteStart));
        CUDA_CHECK(cudaMalloc(&d_A, bytesA));
        CUDA_CHECK(cudaMalloc(&d_B, bytesB));
        CUDA_CHECK(cudaMalloc(&d_C, bytesC));

        CUDA_CHECK(cudaEventRecord(h2dStart));
        CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaEventRecord(start));

        gemm_naive_kernel<T, Acc><<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K, Bsize, Fusion);
        if(Epl){
            addBias<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize, (Acc)0.1);
            naiveReLU<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize);
        }

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        CUDA_CHECK(cudaMemcpy(h_C, d_C, bytesC, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(h2dStop));
        CUDA_CHECK(cudaEventSynchronize(h2dStop));

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        CUDA_CHECK(cudaEventRecord(eteStop));
        CUDA_CHECK(cudaEventSynchronize(eteStop));

        float ms_total = 0;
        float h2dTotal = 0;
        float eteTotal = 0;

        CUDA_CHECK(cudaEventElapsedTime(&ms_total, start, stop));
        CUDA_CHECK(cudaEventElapsedTime(&h2dTotal, h2dStart, h2dStop));
        CUDA_CHECK(cudaEventElapsedTime(&eteTotal, eteStart, eteStop));

        times[r] = (double)ms_total;
        times[r+n_reps] = (double)h2dTotal;
        times[r+n_reps*2] = (double)eteTotal;
    }

    std::sort(times, times + n_reps);
    std::sort(times+n_reps, times+n_reps*2);
    std::sort(times+n_reps*2, times+n_reps*3);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(h2dStart));
    CUDA_CHECK(cudaEventDestroy(h2dStop));
    CUDA_CHECK(cudaEventDestroy(eteStart));
    CUDA_CHECK(cudaEventDestroy(eteStop));

    return times;
}

template <typename T, typename Acc, int BM, int BN, int BK, int TM>
__global__ void gemm_tiled_kernel(const T* __restrict__ A, const T* __restrict__ B, Acc* __restrict__ C, int M, int N, int K, int Bsize, bool Fusion) {
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int batch     = blockIdx.z;

    __shared__ T As[BM * BK];
    __shared__ T Bs[BK * BN];

    const int thread_col = threadIdx.x % BN;
    const int thread_row = threadIdx.x / BN;  

    const T* A_batch = A + static_cast<size_t>(batch) * M * K;
    const T* B_batch = B + static_cast<size_t>(batch) * K * N;
    Acc*     C_batch = C + static_cast<size_t>(batch) * M * N;

    const T* A_tile = A_batch + static_cast<size_t>(block_row) * K;
    const T* B_tile = B_batch + block_col;
    Acc*     C_tile = C_batch + static_cast<size_t>(block_row) * N + block_col;

    const int inner_row_a = threadIdx.x / BK;
    const int inner_col_a = threadIdx.x % BK;
    const int inner_row_b = threadIdx.x / BN;
    const int inner_col_b = threadIdx.x % BN;

    Acc acc[TM];
    #pragma unroll
    for (int i = 0; i < TM; ++i) acc[i] = static_cast<T>(0.0f);

    //"Swipe to the right" for loop
    for (int k0 = 0; k0 < K; k0 += BK) {
        //Load of block performed by every thread in the grid, 64x8 matrices in this configuration
        //A has probably uncoalesced accesses
        As[inner_row_a * BK + inner_col_a] = A_tile[static_cast<size_t>(inner_row_a) * K + inner_col_a];
        Bs[inner_row_b * BN + inner_col_b] = B_tile[static_cast<size_t>(inner_row_b) * N + inner_col_b];
        __syncthreads();

        A_tile += BK;
        B_tile += static_cast<size_t>(BK) * N;

        //B is kept fixed while A moves laterally to accumulate block (every thread accumulates 8 elements before moving)
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            T b_val = Bs[k * BN + thread_col];   
            //This for is a rightward movement of the A matrix (thread_row * TM + i identifies the row and iterates along it, k moves along the column)
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                T a_val = As[(thread_row * TM + i) * BK + k];
                acc[i] += (Acc)a_val * (Acc)b_val;          
            }
        }
        __syncthreads();
    }

    //Final reduction among all blocks spanning the K dimension
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        if (Fusion){
            acc[i] += BIAS;
            C_tile[static_cast<size_t>(thread_row * TM + i) * N + thread_col] = max((Acc)0, (Acc)acc[i]);
            //C_tile[static_cast<size_t>(thread_row * TM + i) * N + thread_col] =  (float)0.5 * acc[i] * (1 + std::tanh(std::sqrt(2/3.141593) * acc[i] + 0.044715 * std::pow(acc[i], 3)));
        }
        else{
            C_tile[static_cast<size_t>(thread_row * TM + i) * N + thread_col] = acc[i];
        }
    }
}

template <typename T, typename Acc, int BM, int BN, int BK, int TM>
__global__ void gemm_tiled_kernel_optimized(const T* __restrict__ A, const T* __restrict__ B, Acc* __restrict__ C, int M, int N, int K, int Bsize, bool Fusion) {
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int batch     = blockIdx.z;

    constexpr int NT = (BM * BN) / TM;
    __shared__ T As[BM * BK];
    __shared__ T Bs[BK * BN];

    const int thread_col = threadIdx.x % BN;
    const int thread_row = threadIdx.x / BN;  

    const T* A_batch = A + static_cast<size_t>(batch) * M * K;
    const T* B_batch = B + static_cast<size_t>(batch) * K * N;
    Acc*     C_batch = C + static_cast<size_t>(batch) * M * N;

    const T* A_tile = A_batch + static_cast<size_t>(block_row) * K;
    const T* B_tile = B_batch + block_col;
    Acc*     C_tile = C_batch + static_cast<size_t>(block_row) * N + block_col;

    const int inner_row_a = threadIdx.x / BK;
    const int inner_col_a = threadIdx.x % BK;
    const int inner_row_b = threadIdx.x / BN;
    const int inner_col_b = threadIdx.x % BN;

    Acc acc[TM];
    #pragma unroll
    for (int i = 0; i < TM; ++i) acc[i] = static_cast<T>(0.0f);

    //"Swipe to the right" for loop
    for (int k0 = 0; k0 < K; k0 += BK) {
        //Load of block performed by every thread in the grid, 64x8 matrices in this configuration
        //A has probably uncoalesced accesses
        for (int i = threadIdx.x; i < BM * BK; i += NT)
            As[i] = A_tile[static_cast<size_t>(i / BK) * K + (i % BK)];
        for (int i = threadIdx.x; i < BK * BN; i += NT)
            Bs[i] = B_tile[static_cast<size_t>(i / BN) * N + (i % BN)];
        __syncthreads();

        A_tile += BK;
        B_tile += static_cast<size_t>(BK) * N;

        //B is kept fixed while A moves laterally to accumulate block (every thread accumulates 8 elements before moving)
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            T b_val = Bs[k * BN + thread_col];   
            //This for is a rightward movement of the A matrix (thread_row * TM + i identifies the row and iterates along it, k moves along the column)
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                T a_val = As[(thread_row * TM + i) * BK + k];
                acc[i] += (Acc)a_val * (Acc)b_val;          
            }
        }
        __syncthreads();
    }

    //Final reduction among all blocks spanning the K dimension
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        if (Fusion){
            acc[i] += (Acc)BIAS;
            C_tile[static_cast<size_t>(thread_row * TM + i) * N + thread_col] = max((Acc)0, (Acc)acc[i]);
            //C_tile[static_cast<size_t>(thread_row * TM + i) * N + thread_col] =  (float)0.5 * acc[i] * (1 + std::tanh(std::sqrt(2/3.141593) * acc[i] + 0.044715 * std::pow(acc[i], 3)));
        }else{
            C_tile[static_cast<size_t>(thread_row * TM + i) * N + thread_col] = acc[i];
        }
    }
}

template <typename T, typename Acc>
double* gemm_tiled_timed(const T* h_A, const T* h_B, Acc* h_C, int M, int N, int K, int Bsize, int n_reps, bool Fusion, bool Epl) {
    constexpr int BM = 32, BN = 32, BK = 8, TM = 4;

    size_t bytesA = static_cast<size_t>(M) * K * Bsize * sizeof(T);
    size_t bytesB = static_cast<size_t>(K) * N * Bsize * sizeof(T);
    size_t bytesC = static_cast<size_t>(M) * N * Bsize * sizeof(Acc);

    T *d_A = nullptr, *d_B = nullptr;
    Acc *d_C = nullptr;
    double* times = new double[n_reps*3];
    CUDA_CHECK(cudaMalloc(&d_A, bytesA));
    CUDA_CHECK(cudaMalloc(&d_B, bytesB));
    CUDA_CHECK(cudaMalloc(&d_C, bytesC));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

    dim3 blockDim((BM * BN) / TM);          
    dim3 gridDim(N / BN, M / BM, Bsize);

    gemm_tiled_kernel<T, Acc, BM, BN, BK, TM><<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K, Bsize, Fusion);
    if (Epl){
        dim3 blockDim(16, 16, 1);
        dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
                 (M + blockDim.y - 1) / blockDim.y,
                 (Bsize + blockDim.z - 1) / blockDim.z);
        addBias<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize, (Acc)0.1);
        naiveReLU<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop, h2dStart, h2dStop, eteStart, eteStop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventCreate(&h2dStart));
    CUDA_CHECK(cudaEventCreate(&h2dStop));
    CUDA_CHECK(cudaEventCreate(&eteStart));
    CUDA_CHECK(cudaEventCreate(&eteStop));

    for (int r = 0; r < n_reps; ++r) {
        CUDA_CHECK(cudaEventRecord(eteStart));
        CUDA_CHECK(cudaMalloc(&d_A, bytesA));
        CUDA_CHECK(cudaMalloc(&d_B, bytesB));
        CUDA_CHECK(cudaMalloc(&d_C, bytesC));

        CUDA_CHECK(cudaEventRecord(h2dStart));
        CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

        dim3 blockDim((BM * BN) / TM);          
        dim3 gridDim(N / BN, M / BM, Bsize);

        CUDA_CHECK(cudaEventRecord(start));
        gemm_tiled_kernel<T, Acc, BM, BN, BK, TM><<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K, Bsize, Fusion);
        
        if(Epl){
            dim3 blockDim(16, 16, 1);
            dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
            (M + blockDim.y - 1) / blockDim.y,
            (Bsize + blockDim.z - 1) / blockDim.z);
            addBias<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize, (Acc)0.1);
            naiveReLU<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize);
        }

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaMemcpy(h_C, d_C, bytesC, cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaEventRecord(h2dStop));
        CUDA_CHECK(cudaEventSynchronize(h2dStop));

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));

        CUDA_CHECK(cudaEventRecord(eteStop));
        CUDA_CHECK(cudaEventSynchronize(eteStop));

        float ms_total = 0.0f;
        float h2dTotal = 0.0f;
        float eteTotal = 0.0f;

        CUDA_CHECK(cudaEventElapsedTime(&ms_total, start, stop));
        CUDA_CHECK(cudaEventElapsedTime(&h2dTotal, h2dStart, h2dStop));
        CUDA_CHECK(cudaEventElapsedTime(&eteTotal, eteStart, eteStop));
        times[r] = ms_total;
        times[r + n_reps] = ms_total;
        times[r + n_reps*2] = ms_total;
    }
    std::sort(times, times + n_reps );
    std::sort(times + n_reps, times + n_reps * 2 );
    std::sort(times + n_reps*2, times + n_reps * 3 );

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(h2dStart));
    CUDA_CHECK(cudaEventDestroy(h2dStop));
    CUDA_CHECK(cudaEventDestroy(eteStart));
    CUDA_CHECK(cudaEventDestroy(eteStop));

    return times;
}


template <typename T, typename Acc, int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_tiled_kernel_2D(const T* __restrict__ A, const T* __restrict__ B, Acc* __restrict__ C, int M, int N, int K, int Bsize, bool Fusion) {
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int batch     = blockIdx.z;

    __shared__ T As[BM * BK];
    __shared__ T Bs[BK * BN];

    //Same division as before except the new inner block dimension is accounted
    const int thread_col = threadIdx.x % (BN / TN);
    const int thread_row = threadIdx.x / (BN / TN);

    const T* A_batch = A + static_cast<size_t>(batch) * M * K;
    const T* B_batch = B + static_cast<size_t>(batch) * K * N;
    Acc*     C_batch = C + static_cast<size_t>(batch) * M * N;

    const T* A_tile = A_batch + static_cast<size_t>(block_row) * K;
    const T* B_tile = B_batch + block_col;
    Acc*     C_tile = C_batch + static_cast<size_t>(block_row) * N + block_col;
    int numThreads = (BM/TM) * (BN/TN);

    const int strideA = numThreads / BK;
    const int innerRowA = threadIdx.x / BK;
    const int innerColA = threadIdx.x % BK;

    const int strideB = numThreads / BN;
    const int innerRowB = threadIdx.x / BN;
    const int innerColB = threadIdx.x % BN;

    T a_val[TM] = {0.0};
    T b_val[TN] = {0.0};
    Acc thread_results[TM * TN] = {0.0};


    //"Move to the right(for A) and down(for B)" for loop
    for (int k0 = 0; k0 < K; k0 += BK) {
        //Load vertically the elements of A (for loop strides the rows of A)
        for (uint loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
            As[(innerRowA + loadOffset) * BK + innerColA] =
                A_tile[(innerRowA + loadOffset) * K + innerColA];
        }
        //Load vertically the elements of B (for loop also strides the rows of B, possible missed coalescing in A???)
        for (uint loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
            Bs[(innerRowB + loadOffset) * BN + innerColB] =
                B_tile[(innerRowB + loadOffset) * N + innerColB];
        }
        __syncthreads();

        A_tile += BK;
        B_tile += static_cast<size_t>(BK) * N;

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            T a_val[TM] = {0.0};
            T b_val[TN] = {0.0};
            #pragma unroll
            //Same as the 1D version of movement (right)
            for (int i = 0; i < TM; ++i) {
                a_val[i] = As[(thread_row * TM + i) * BK + k];
            }
            //Same as the 1D but for the B matrix (right)
            for(int i = 0;i < TN; ++i){
                b_val[i] = Bs[k * BN + thread_col * TN + i];
            }

            //Entire reduction of sub-block assigned to the thread
            for(int i = 0;i < TM;i++){
                for(int j = 0;j < TN; j++){
                    thread_results[i * TN + j] += (Acc)a_val[i] * (Acc)b_val[j];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        for(int j = 0; j < TN; j++){
            if (Fusion){
                thread_results[i * TN + j] += BIAS;
                C_tile[static_cast<size_t>(thread_row * TM + i) * N + (thread_col * TN + j)] = max((Acc)0, (Acc)thread_results[i * TN + j]);
                // GELU C_tile[static_cast<size_t>(thread_row * TM + i) * N + thread_col] =  (float)0.5 * thread_results[i * TN + j] * (1 + std::tanh(std::sqrt(2/3.141593) * thread_results[i * TN + j] + 0.044715 * std::pow(thread_results[i * TN + j], 3)));

            }else{
                C_tile[static_cast<size_t>(thread_row * TM + i) * N + (thread_col * TN + j)] = (Acc)thread_results[i * TN + j];
            }
        }    
    }
}

template <typename T, typename Acc, int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_tiled_kernel_2D_optimized(const T* __restrict__ A, const T* __restrict__ B, Acc* __restrict__ C, int M, int N, int K, int Bsize, bool Fusion) {
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int batch     = blockIdx.z;

    constexpr int PAD_A     = (sizeof(T) == 2) ? 2 : 1;
    constexpr int PAD_B     = (sizeof(T) == 2) ? 2 : 1;
    constexpr int AS_STRIDE = BK + PAD_A;
    constexpr int BS_STRIDE = BN + PAD_B;

    __shared__ T As[BM * AS_STRIDE];
    __shared__ T Bs[BK * BS_STRIDE];

    //Same division as before except the new inner block dimension is accounted
    const int thread_col = threadIdx.x % (BN / TN);
    const int thread_row = threadIdx.x / (BN / TN);
    constexpr int COLS_PER_ROW = BN / TN; // es. 32 / 4 = 8 thread per riga

    const T* A_batch = A + static_cast<size_t>(batch) * M * K;
    const T* B_batch = B + static_cast<size_t>(batch) * K * N;
    Acc*     C_batch = C + static_cast<size_t>(batch) * M * N;

    const T* A_tile = A_batch + static_cast<size_t>(block_row) * K;
    const T* B_tile = B_batch + block_col;
    Acc*     C_tile = C_batch + static_cast<size_t>(block_row) * N + block_col;
    int numThreads = (BM/TM) * (BN/TN);

    const int strideA = numThreads / BK;
    const int innerRowA = threadIdx.x / BK;
    const int innerColA = threadIdx.x % BK;

    const int strideB = numThreads / BN;
    const int innerRowB = threadIdx.x / BN;
    const int innerColB = threadIdx.x % BN;

    T a_val[TM] = {0.0};
    T b_val[TN] = {0.0};
    Acc thread_results[TM * TN] = {0.0};


    //"Move to the right(for A) and down(for B)" for loop
    for (int k0 = 0; k0 < K; k0 += BK) {
        //Load vertically the elements of A (for loop strides the rows of A)
        for (uint loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
            As[(innerRowA + loadOffset) * AS_STRIDE + innerColA] =
                A_tile[(innerRowA + loadOffset) * K + innerColA];
        }
        //Load vertically the azzera la memoria. Se il kerneelements of B (for loop also strides the rows of B, possible missed coalescing in A(Coalescing is already there, just use K >= 32)
        for (uint loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
            Bs[(innerRowB + loadOffset) * BS_STRIDE + innerColB] =
                B_tile[(innerRowB + loadOffset) * N + innerColB];
        }
        __syncthreads();

        A_tile += BK;
        B_tile += static_cast<size_t>(BK) * N;

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            T a_val[TM] = {0.0};
            T b_val[TN] = {0.0};
            #pragma unroll
            //Same as the 1D version of movement (right)
            //Bank conflict qui determinato dalla grandezza di BK, visto che i thread caricano la matrice A verticalmente in base a quanti elementi orizzontali ho 
            //Per ogni thread avrò un bank conflict su di essi, se tengo BK a 32, se scendo con TN teoricamente dovrebbe diminuire
            for (int i = 0; i < TM; ++i) {
                a_val[i] = As[(thread_row * TM + i) * AS_STRIDE + k];
            }
            //Same as the 1D but for the B matrix (right)
            for(int i = 0;i < TN; ++i){
                b_val[i] = Bs[k * BS_STRIDE + (thread_col + i * COLS_PER_ROW)];
            }

            //Entire reduction of sub-block assigned to the thread
            for(int i = 0;i < TM;i++){
                for(int j = 0;j < TN; j++){
                    thread_results[i * TN + j] += (Acc)a_val[i] * (Acc)b_val[j];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        for(int j = 0; j < TN; j++){
            if (Fusion){
                thread_results[i * TN + j] += (Acc)BIAS;
                C_tile[static_cast<size_t>(thread_row * TM + i) * N + (thread_col * TN + j)] = max((Acc)0, (Acc)thread_results[i * TN + j]);
                // GELU C_tile[static_cast<size_t>(thread_row * TM + i) * N + thread_col] =  (float)0.5 * thread_results[i * TN + j] * (1 + std::tanh(std::sqrt(2/3.141593) * thread_results[i * TN + j] + 0.044715 * std::pow(thread_results[i * TN + j], 3)));

            }else{
                int col = thread_col + j * COLS_PER_ROW;
                C_tile[static_cast<size_t>(thread_row * TM + i) * N + col] = thread_results[i * TN + j];
            }
        }    
    }
}

template <typename T, typename Acc>
double gemm_tiled_timed_2D(const T* h_A, const T* h_B, Acc* h_C, int M, int N, int K, int Bsize, int n_reps, bool Fusion, bool Epl) {
    constexpr int BM = 64, BN = 64, BK = 64, TM = 4, TN = 4;

    size_t bytesA = static_cast<size_t>(M) * K * Bsize * sizeof(T);
    size_t bytesB = static_cast<size_t>(K) * N * Bsize * sizeof(T);
    size_t bytesC = static_cast<size_t>(M) * N * Bsize * sizeof(Acc);

    T *d_A = nullptr, *d_B = nullptr;
    Acc *d_C = nullptr;
    float times[n_reps] = {0.0f};
    CUDA_CHECK(cudaMalloc(&d_A, bytesA));
    CUDA_CHECK(cudaMalloc(&d_B, bytesB));
    CUDA_CHECK(cudaMalloc(&d_C, bytesC));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

    dim3 blockDim((BM * BN) / TM);          
    dim3 gridDim(N / BN, M / BM, Bsize);

    gemm_tiled_kernel_2D<T, Acc, BM, BN, BK, TM, TN><<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K, Bsize, Fusion);

    if (Epl){
        dim3 blockDim(16, 16, 1);
        dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
            (M + blockDim.y - 1) / blockDim.y,
            (Bsize + blockDim.z - 1) / blockDim.z);
        naiveReLU<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize);
        addBias<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize, (Acc)0.1);
       
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop, h2dStart, h2dStop, eteStart, eteStop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventCreate(&h2dStart));
    CUDA_CHECK(cudaEventCreate(&h2dStop));
    CUDA_CHECK(cudaEventCreate(&eteStart));
    CUDA_CHECK(cudaEventCreate(&eteStop));

    for (int r = 0; r < n_reps; ++r) {
        CUDA_CHECK(cudaEventRecord(eteStart));
        CUDA_CHECK(cudaMalloc(&d_A, bytesA));
        CUDA_CHECK(cudaMalloc(&d_B, bytesB));
        CUDA_CHECK(cudaMalloc(&d_C, bytesC));

        CUDA_CHECK(cudaEventRecord(h2dStart));
        CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaEventRecord(start));
        dim3 blockDim((BM / TM) * (BN / TN));          
        dim3 gridDim(N / BN, M / BM, Bsize);

        gemm_tiled_kernel_2D<T, Acc, BM, BN, BK, TM, TN><<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K, Bsize, Fusion);

        if (Epl){
            dim3 blockDim(16, 16, 1);
            dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
                (M + blockDim.y - 1) / blockDim.y,
                (Bsize + blockDim.z - 1) / blockDim.z);
            naiveReLU<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize);
            addBias<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize, (Acc)0.1);
        }

         CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        CUDA_CHECK(cudaMemcpy(h_C, d_C, bytesC, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(h2dStop));
        CUDA_CHECK(cudaEventSynchronize(h2dStop));

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        CUDA_CHECK(cudaEventRecord(eteStop));
        CUDA_CHECK(cudaEventSynchronize(eteStop));

        float ms_total = 0;
        float h2dTotal = 0;
        float eteTotal = 0;

        CUDA_CHECK(cudaEventElapsedTime(&ms_total, start, stop));
        CUDA_CHECK(cudaEventElapsedTime(&h2dTotal, h2dStart, h2dStop));
        CUDA_CHECK(cudaEventElapsedTime(&eteTotal, eteStart, eteStop));

        times[r] = (double)ms_total;
        times[r+n_reps] = (double)h2dTotal;
        times[r+n_reps*2] = (double)eteTotal;
    }
    std::sort(times, times + n_reps);
    std::sort(times+n_reps, times+n_reps*2);
    std::sort(times+n_reps*2, times+n_reps*3);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(h2dStart));
    CUDA_CHECK(cudaEventDestroy(h2dStop));
    CUDA_CHECK(cudaEventDestroy(eteStart));
    CUDA_CHECK(cudaEventDestroy(eteStop));

    return times;
}

//Division in block, warps, threads
template <typename T, typename Acc, int BM, int BN, int BK, int TM, int TN, int WN, int WM>
__global__ void gemm_warptiled_kernel(const T* __restrict__ A, const T* __restrict__ B, Acc* __restrict__ C, int M, int N, int K, int Bsize, bool Fusion) {
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int batch     = blockIdx.z;
    const int WNITER    = 2;

    //Defining the space for every warp, same as before but on new sizes, dividing the block in warp chunks
    constexpr int WARPSIZE = 32;
    const int warpIdx = threadIdx.x / WARPSIZE;
    const int warpCol = warpIdx % (BN / WN);
    const int warpRow = warpIdx / (BN / WN);
    constexpr int A_CHUNK = TM * BK;
    constexpr int A_LD    = A_CHUNK + 4 / sizeof(T);       // +1 float, +2 half, +4 int8
    constexpr int AS_SIZE = BM * BK + (BM * BK) / 32;

    //Number of M iteration depends on warp chunk size and thread chunk size
    constexpr int WMITER = WN * WM / (TN * TM * WARPSIZE * WNITER);
    constexpr int WSUBM = WM / WMITER;
    constexpr int WSUBN = WN / WNITER;

    //Thread in the subtile
    const int threadIdxWarp = threadIdx.x % WARPSIZE;
    const int threadColWarp = threadIdxWarp % (WSUBN / TN);
    const int threadRowWarp = threadIdxWarp / (WSUBN / TN);

    __shared__ T As[(BM / TM) * A_LD];
    __shared__ T Bs[BK * BN];

    const T* A_batch = A + static_cast<size_t>(batch) * M * K;
    const T* B_batch = B + static_cast<size_t>(batch) * K * N;
    Acc*     C_batch = C + static_cast<size_t>(batch) * M * N;

    const T* A_tile = A_batch + static_cast<size_t>(block_row) * K;
    const T* B_tile = B_batch + block_col;
    Acc*       C_tile = C_batch + static_cast<size_t>(block_row) * N + block_col;
    int numThreads = (BM/WM)*(BN/WN)*WARPSIZE;

    //Loading is the same ad 2D
    const int strideA = numThreads / BK;
    const int innerRowA = threadIdx.x / BK;
    const int innerColA = threadIdx.x % BK;

    const int strideB = numThreads / BN;
    const int innerRowB = threadIdx.x / BN;
    const int innerColB = threadIdx.x % BN;

    T a_val[WMITER * TM] = {0.0};
    T b_val[WNITER * TN] = {0.0};
    T thread_results[WMITER * TM * TN * WNITER] = {0.0};

    for (int k0 = 0; k0 < K; k0 += BK) {
        //Same loading structure as last kernel 
        for (uint loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
            const int row = innerRowA + loadOffset;
            As[(row / TM) * A_LD + (row % TM) * BK + innerColA] =
                A_tile[row * K + innerColA];
        }
        for (uint loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
            Bs[(innerRowB + loadOffset) * BN + innerColB] =
                B_tile[(innerRowB + loadOffset) * N + innerColB];
        }
        __syncthreads();

        A_tile += BK;
        B_tile += static_cast<size_t>(BK) * N;

        int aBase[WMITER];
        #pragma unroll
        for (int i = 0; i < WMITER; ++i)
            aBase[i] = (warpRow * WM / TM + i * WSUBM / TM + threadRowWarp) * A_LD;

        //Again iterating over K (right and down)
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            //WMITER works at warp level, TM works at thread level
            #pragma unroll
            for (int i = 0; i < WMITER; ++i) {
                #pragma unroll
                for (int j = 0; j < TM; ++j)
                    a_val[i * TM + j] = As[aBase[i] + j * BK + k];   // j*BK+k costante dopo l'unroll
            }

            //WNITER works at warp level, TN works at thread level
            for (int i = 0; i < WNITER; ++i) {
                for(int j = 0; j < TN; ++j)
                    b_val[i * TN + j] = Bs[k * BN + (warpCol * WN + i * WSUBN + threadColWarp * TN + j)];
            }

            //Thread reduction schema, (subRow * TM + i identifies the row, multiplied for WNITER * TN as leading dimension), (subCol * TN + j identifies a column)
            for(int subRow = 0;subRow < WMITER; ++subRow){
                for(int subCol = 0;subCol < WNITER; ++subCol){
                    for(int i = 0; i < TM; ++i){
                        for(int j = 0; j < TN; j++){
                            thread_results[(subRow * TM + i) * (WNITER * TN) + (subCol * TN) + j] +=
                            a_val[subRow * TM + i] * b_val[subCol * TN + j];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    //SubRow and SubCol is the division of the chunk for the warp to reduce, TM and TN are the elements every thread in the warp reduces
    for(int subRow = 0;subRow < WMITER; ++subRow){
        for(int subCol = 0;subCol < WNITER; ++subCol){
            for(int i = 0; i < TM; ++i){
                for(int j = 0; j < TN; j++){
                    if (Fusion){
                        Acc Tr = (Acc)thread_results[(subRow * TM + i) * (WNITER * TN) + (subCol * TN) + j];
                        Tr += (Acc)BIAS;
                        C_tile[(warpRow * WM + subRow * WSUBM + threadRowWarp * TM + i) * N
                        + (warpCol * WN + subCol * WSUBN + threadColWarp * TN + j)]
                            = max((Acc)0, Tr);
                        //Questo va un po' ridotto forse prima di mettere la GeLU
                        //C_tile[(warpRow * WM + subRow * WSUBM + threadRowWarp * TM + i) * N
                        //+ (warpCol * WN + subCol * WSUBN + threadColWarp * TN + j)]
                        //    = (float)0.5 * Tr * (1 + std::tanh(std::sqrt(2/3.141593) * Tr + 0.044715 * std::pow(Tr, 3)));
                    }else{
                        C_tile[(warpRow * WM + subRow * WSUBM + threadRowWarp * TM + i) * N
                        + (warpCol * WN + subCol * WSUBN + threadColWarp * TN + j)]
                        = thread_results[(subRow * TM + i) * (WNITER * TN) + (subCol * TN) + j];
 
                    }
                }
            }
        }
    }
}

//Division in block, warps, threads
template <typename T, typename Acc, int BM, int BN, int BK, int TM, int TN, int WN, int WM>
__global__ void gemm_warptiled_kernel_optimized(const T* __restrict__ A, const T* __restrict__ B, Acc* __restrict__ C, int M, int N, int K, int Bsize, bool Fusion) {
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int batch     = blockIdx.z;
    const int WNITER    = 2;

    //Defining the space for every warp, same as before but on new sizes, dividing the block in warp chunks
    constexpr int WARPSIZE = 32;
    const int warpIdx = threadIdx.x / WARPSIZE;
    const int warpCol = warpIdx % (BN / WN);
    const int warpRow = warpIdx / (BN / WN);

    //Number of M iteration depends on warp chunk size and thread chunk size
    constexpr int WMITER = WN * WM / (TN * TM * WARPSIZE * WNITER);
    constexpr int WSUBM = WM / WMITER;
    constexpr int WSUBN = WN / WNITER;

    //Thread in the subtile
    const int threadIdxWarp = threadIdx.x % WARPSIZE;
    const int threadColWarp = threadIdxWarp % (WSUBN / TN);
    const int threadRowWarp = threadIdxWarp / (WSUBN / TN);

    __shared__ T As[BM * BK];
    __shared__ T Bs[BK * BN];

    const T* A_batch = A + static_cast<size_t>(batch) * M * K;
    const T* B_batch = B + static_cast<size_t>(batch) * K * N;
    Acc*     C_batch = C + static_cast<size_t>(batch) * M * N;

    const T* A_tile = A_batch + static_cast<size_t>(block_row) * K;
    const T* B_tile = B_batch + block_col;
    Acc*     C_tile = C_batch + static_cast<size_t>(block_row) * N + block_col;
    int numThreads = (BM/WM)*(BN/WN)*WARPSIZE;

    //Loading is the same ad 2D
    const int strideA = numThreads / BK;
    const int innerRowA = threadIdx.x / BK;
    const int innerColA = threadIdx.x % BK;

    const int strideB = numThreads / BN;
    const int innerRowB = threadIdx.x / BN;
    const int innerColB = threadIdx.x % BN;

    T a_val[WMITER * TM] = {0.0};
    T b_val[WNITER * TN] = {0.0};
    T thread_results[WMITER * TM * TN * WNITER] = {0.0};

    for (int k0 = 0; k0 < K; k0 += BK) {
        //Same loading structure as last kernel 
        for (uint loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
            As[(innerRowA + loadOffset) * BK + innerColA] =
                A_tile[(innerRowA + loadOffset) * K + innerColA];
        }
        for (uint loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
            Bs[(innerRowB + loadOffset) * BN + innerColB] =
                B_tile[(innerRowB + loadOffset) * N + innerColB];
        }
        __syncthreads();

        A_tile += BK;
        B_tile += static_cast<size_t>(BK) * N;

        //Again iterating over K (right and down)
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            //WMITER works at warp level, TM works at thread level
            for (int i = 0; i < WMITER; ++i) {
                for(int j = 0; j < TM; ++j)
                    a_val[i * TM + j] = As[(warpRow * WM + i * WSUBM + threadRowWarp * TM + j) * BK + k];
            }

            //WNITER works at warp level, TN works at thread level
            for (int i = 0; i < WNITER; ++i) {
                for(int j = 0; j < TN; ++j)
                    b_val[i * TN + j] = Bs[k * BN + (warpCol * WN + i * WSUBN + threadColWarp * TN + j)];
            }

            //Thread reduction schema, (subRow * TM + i identifies the row, multiplied for WNITER * TN as leading dimension), (subCol * TN + j identifies a column)
            for(int subRow = 0;subRow < WMITER; ++subRow){
                for(int subCol = 0;subCol < WNITER; ++subCol){
                    for(int i = 0; i < TM; ++i){
                        for(int j = 0; j < TN; j++){
                            thread_results[(subRow * TM + i) * (WNITER * TN) + (subCol * TN) + j] +=
                            a_val[subRow * TM + i] * b_val[subCol * TN + j];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    //SubRow and SubCol is the division of the chunk for the warp to reduce, TM and TN are the elements every thread in the warp reduces
    for(int subRow = 0;subRow < WMITER; ++subRow){
        for(int subCol = 0;subCol < WNITER; ++subCol){
            for(int i = 0; i < TM; ++i){
                for(int j = 0; j < TN; j++){
                    if (Fusion){
                        Acc Tr = (Acc)thread_results[(subRow * TM + i) * (WNITER * TN) + (subCol * TN) + j];
                        Tr += (Acc)BIAS;
                        C_tile[(warpRow * WM + subRow * WSUBM + threadRowWarp * TM + i) * N
                        + (warpCol * WN + subCol * WSUBN + threadColWarp * TN + j)]
                            = max((Acc)0, (Acc)thread_results[(subRow * TM + i) * (WNITER * TN) + (subCol * TN) + j]);

                        //C_tile[(warpRow * WM + subRow * WSUBM + threadRowWarp * TM + i) * N
                        //+ (warpCol * WN + subCol * WSUBN + threadColWarp * TN + j)]
                        //    = (float)0.5 * Tr * (1 + std::tanh(std::sqrt(2/3.141593) * Tr + 0.044715 * std::pow(Tr, 3)));
                    }else{
                        C_tile[(warpRow * WM + subRow * WSUBM + threadRowWarp * TM + i) * N
                        + (warpCol * WN + subCol * WSUBN + threadColWarp * TN + j)]
                        = thread_results[(subRow * TM + i) * (WNITER * TN) + (subCol * TN) + j];
 
                    }
                }
            }
        }
    }
}


template <typename T, typename Acc>
double* gemm_warptiled_timed(const T* h_A, const T* h_B, Acc* h_C, int M, int N, int K, int Bsize, int n_reps, bool Fusion, bool Epl) {
    constexpr int BM = 64, BN = 64, BK = 8, TM = 4, TN = 4, WN = 32, WM = 64;

    size_t bytesA = static_cast<size_t>(M) * K * Bsize * sizeof(T);
    size_t bytesB = static_cast<size_t>(K) * N * Bsize * sizeof(T);
    size_t bytesC = static_cast<size_t>(M) * N * Bsize * sizeof(Acc);

    T *d_A = nullptr, *d_B = nullptr;
    Acc *d_C = nullptr;
    double *times = new double[n_reps*3];
    CUDA_CHECK(cudaMalloc(&d_A, bytesA));
    CUDA_CHECK(cudaMalloc(&d_B, bytesB));
    CUDA_CHECK(cudaMalloc(&d_C, bytesC));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

    const int WARPSIZE = 32;
    const int NUM_WARPS = (BM/WM) * (BN/WN);
    const int NUM_THREADS = NUM_WARPS * WARPSIZE;
    dim3 blockDim(NUM_THREADS); 
    dim3 gridDim(N / BN, M / BM, Bsize);

    gemm_warptiled_kernel<T, Acc, BM, BN, BK, TM, TN, WN, WM><<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K, Bsize, Fusion);

    if (Epl){
        dim3 blockDim(16, 16, 1);
        dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
            (M + blockDim.y - 1) / blockDim.y,
            (Bsize + blockDim.z - 1) / blockDim.z);

        addBias<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize, (Acc)0.1);
        naiveReLU<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize);

    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop, h2dStart, h2dStop, eteStart, eteStop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventCreate(&h2dStart));
    CUDA_CHECK(cudaEventCreate(&h2dStop));
    CUDA_CHECK(cudaEventCreate(&eteStart));
    CUDA_CHECK(cudaEventCreate(&eteStop));


    for (int r = 0; r < n_reps; ++r) {
        CUDA_CHECK(cudaEventRecord(eteStart));
        CUDA_CHECK(cudaMalloc(&d_A, bytesA));
        CUDA_CHECK(cudaMalloc(&d_B, bytesB));
        CUDA_CHECK(cudaMalloc(&d_C, bytesC));

        CUDA_CHECK(cudaEventRecord(h2dStart));
        CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaEventRecord(start));
        dim3 blockDim(NUM_THREADS); 
        dim3 gridDim(N / BN, M / BM, Bsize);
        gemm_warptiled_kernel<T, Acc, BM, BN, BK, TM, TN, WN, WM><<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K, Bsize, Fusion);

        if (Epl){
            dim3 blockDim(16, 16, 1);
            dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
                (M + blockDim.y - 1) / blockDim.y,
                (Bsize + blockDim.z - 1) / blockDim.z);
            addBias<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize, (Acc)0.1);
            naiveReLU<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize);           
        }

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        CUDA_CHECK(cudaMemcpy(h_C, d_C, bytesC, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(h2dStop));
        CUDA_CHECK(cudaEventSynchronize(h2dStop));

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        CUDA_CHECK(cudaEventRecord(eteStop));
        CUDA_CHECK(cudaEventSynchronize(eteStop));

        float ms_total = 0;
        float h2dTotal = 0;
        float eteTotal = 0;

        CUDA_CHECK(cudaEventElapsedTime(&ms_total, start, stop));
        CUDA_CHECK(cudaEventElapsedTime(&h2dTotal, h2dStart, h2dStop));
        CUDA_CHECK(cudaEventElapsedTime(&eteTotal, eteStart, eteStop));

        times[r] = (double)ms_total;
        times[r+n_reps] = (double)h2dTotal;
        times[r+n_reps*2] = (double)eteTotal;
    }
    std::sort(times, times + n_reps);
    std::sort(times+n_reps, times+n_reps*2);
    std::sort(times+n_reps*2, times+n_reps*3);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(h2dStart));
    CUDA_CHECK(cudaEventDestroy(h2dStop));
    CUDA_CHECK(cudaEventDestroy(eteStart));
    CUDA_CHECK(cudaEventDestroy(eteStop));

    return times;
}


template <typename T, typename Acc>
__global__ void batched_mma_kernel(T *a, T *b, Acc *c, int M, int N, int K, int Bsize, bool Fusion) {
    const int WMMA_M = 16;
    const int WMMA_N = 16;
    const int WMMA_K = 16;
 
    int lda = K;
    int ldb = N;
    int ldc = N;

    int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int warpN = (blockIdx.y * blockDim.y + threadIdx.y);

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, Acc> acc_frag;

    for(int batch = 0; batch < Bsize; batch++){
        wmma::fill_fragment(acc_frag, 0.0f);
        int cBatch = batch * M * N;
        int cRow = warpM * WMMA_M;
        int cCol = warpN * WMMA_N;

        for (int i = 0; i < K; i += WMMA_K) {
            int aRow = warpM * WMMA_M;
            int aCol = i;
            int bRow = i;
            int bCol = warpN * WMMA_N;
        
            int aBatch = batch * M * K;
            int bBatch = batch * K * N;
            int aOffset = aBatch + aRow * lda + aCol;
            int bOffset = bBatch + bRow * ldb + bCol; 

            if (aRow < M && aCol < K && bRow < K && bCol < N) {
                wmma::load_matrix_sync(a_frag, a + aOffset, lda);
                wmma::load_matrix_sync(b_frag, b + bOffset, ldb);
                wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
            }
        }

        if (cRow < M && cCol < N) {
            if (Fusion){
                #pragma unroll
                for(int i = 0;i < acc_frag.num_elements;i++){
                    acc_frag.x[i] += (Acc)BIAS;
                    acc_frag.x[i] = max((Acc)0, acc_frag.x[i]);
                    //acc_fram.x[i] = (float)0.5 * acc_frag.x[i] * (1 + std::tanh(std::sqrt(2/3.141593) * acc_frag.x[i] + 0.044715 * std::pow(acc_frag.x[i], 3)));
                }
                wmma::store_matrix_sync(c + cBatch + cRow * ldc + cCol, acc_frag, ldc, wmma::mem_row_major);
            }else{
                wmma::store_matrix_sync(c + cBatch + cRow * ldc + cCol, acc_frag, ldc, wmma::mem_row_major);
            }
        }
    }
}


template <typename T, typename Acc>
double* gemm_tensor_timed(const T* h_A, const T* h_B, Acc* h_C, int M, int N, int K, int Bsize, int n_reps, bool Fusion, bool Epl) {
    size_t bytesA = static_cast<size_t>(M) * K * Bsize * sizeof(T);
    size_t bytesB = static_cast<size_t>(K) * N * Bsize * sizeof(T);
    size_t bytesC = static_cast<size_t>(M) * N * Bsize * sizeof(Acc);

    T *d_A = nullptr, *d_B = nullptr;
    Acc *d_C = nullptr;
    double *times = new double[n_reps*3];

    CUDA_CHECK(cudaMalloc(&d_A, bytesA));
    CUDA_CHECK(cudaMalloc(&d_B, bytesB));
    CUDA_CHECK(cudaMalloc(&d_C, bytesC));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

    int BLKSIZE = 16;
    dim3 blockDim(128, 4);
    dim3 gridDim;
    gridDim.x = (M + (BLKSIZE * blockDim.x / 32 - 1)) / (BLKSIZE * blockDim.x / 32);
    gridDim.y = (N + (BLKSIZE * blockDim.y) - 1) / (BLKSIZE * blockDim.y);
    gridDim.z = 1;

    batched_mma_kernel<T, Acc><<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K, Bsize, Fusion);
    if (Epl){
        dim3 blockDim(16, 16, 1);
        dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
            (M + blockDim.y - 1) / blockDim.y,
            (Bsize + blockDim.z - 1) / blockDim.z);
        addBias<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize);
        naiveReLU<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize);


    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop, h2dStart, h2dStop, eteStart, eteStop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventCreate(&h2dStart));
    CUDA_CHECK(cudaEventCreate(&h2dStop));
    CUDA_CHECK(cudaEventCreate(&eteStart));
    CUDA_CHECK(cudaEventCreate(&eteStop));

    for (int r = 0; r < n_reps; ++r) {
        CUDA_CHECK(cudaEventRecord(eteStart));
        CUDA_CHECK(cudaMalloc(&d_A, bytesA));
        CUDA_CHECK(cudaMalloc(&d_B, bytesB));
        CUDA_CHECK(cudaMalloc(&d_C, bytesC));

        CUDA_CHECK(cudaEventRecord(h2dStart));
        CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaEventRecord(start));
        dim3 blockDim(128, 4);
        dim3 gridDim;
        gridDim.x = (M + (BLKSIZE * blockDim.x / 32 - 1)) / (BLKSIZE * blockDim.x / 32);
        gridDim.y = (N + (BLKSIZE * blockDim.y) - 1) / (BLKSIZE * blockDim.y);
        gridDim.z = 1;
        batched_mma_kernel<T, Acc><<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K, Bsize, Fusion);

        if (Epl){
            dim3 blockDim(16, 16, 1);
            dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
            (M + blockDim.y - 1) / blockDim.y,
            (Bsize + blockDim.z - 1) / blockDim.z);
            addBias<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize);
            naiveReLU<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize);
        }
        
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        CUDA_CHECK(cudaMemcpy(h_C, d_C, bytesC, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(h2dStop));
        CUDA_CHECK(cudaEventSynchronize(h2dStop));

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        CUDA_CHECK(cudaEventRecord(eteStop));
        CUDA_CHECK(cudaEventSynchronize(eteStop));

        float ms_total = 0;
        float h2dTotal = 0;
        float eteTotal = 0;

        CUDA_CHECK(cudaEventElapsedTime(&ms_total, start, stop));
        CUDA_CHECK(cudaEventElapsedTime(&h2dTotal, h2dStart, h2dStop));
        CUDA_CHECK(cudaEventElapsedTime(&eteTotal, eteStart, eteStop));

        times[r] = (double)ms_total;
        times[r+n_reps] = (double)h2dTotal;
        times[r+n_reps*2] = (double)eteTotal;
    }
    std::sort(times, times + n_reps);
    std::sort(times+n_reps, times+n_reps*2);
    std::sort(times+n_reps*2, times+n_reps*3);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(h2dStart));
    CUDA_CHECK(cudaEventDestroy(h2dStop));
    CUDA_CHECK(cudaEventDestroy(eteStart));
    CUDA_CHECK(cudaEventDestroy(eteStop));

    return times;
}


template <typename T, typename Acc, int BM, int BN, int BK, int WM, int WN>
__global__ void tiled_mma_kernel(const T* __restrict__ A, const T* __restrict__ B, Acc* __restrict__ C,
                 int M, int N, int K, int Bsize, bool Fusion)
{
    constexpr int WMMA_M = 16, WMMA_N = 16, WMMA_K = 16;
    constexpr int PAD = 8;
    constexpr int WARPS_M = BM / WM;
    constexpr int WARPS_N = BN / WN;
    constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
    constexpr int FRAG_M = WM / WMMA_M;
    constexpr int FRAG_N = WN / WMMA_N;
    constexpr int LDA = BK + PAD;
    constexpr int LDB = BN + PAD;

    static_assert(BM % WM == 0 && BN % WN == 0, "warp tile deve dividere il block tile");
    static_assert(WM % WMMA_M == 0 && WN % WMMA_N == 0, "warp tile multiplo di 16");
    static_assert(BK % WMMA_K == 0, "BK multiplo di 16");
    static_assert((BM * LDA + BK * LDB) * sizeof(T) <= 48 * 1024, "smem statica > 48KB");

    const int warp_id = threadIdx.x / 32;
    const int warp_m_offset = (warp_id / WARPS_N) * WM;
    const int warp_n_offset = (warp_id % WARPS_N) * WN;

    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int batch     = blockIdx.z;

    const T* A_tile  = A + (size_t)batch * M * K + (size_t)block_row * K;
    const T* B_tile  = B + (size_t)batch * K * N + block_col;
    Acc*     C_batch = C + (size_t)batch * M * N;

    __shared__ T As[BM * LDA];
    __shared__ T Bs[BK * LDB];

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag[FRAG_M][FRAG_N];
    #pragma unroll
    for (int i = 0; i < FRAG_M; i++)
        #pragma unroll
        for (int j = 0; j < FRAG_N; j++)
            wmma::fill_fragment(c_frag[i][j], 0.0f);

    for (int k0 = 0; k0 < K; k0 += BK) {
        // A: tile BM x BK, thread consecutivi su colonne consecutive (coalesced)
        #pragma unroll
        for (int idx = threadIdx.x; idx < BM * BK; idx += NUM_THREADS) {
            int r = idx / BK, c = idx % BK;
            As[r * LDA + c] = A_tile[(size_t)r * K + c];
        }
        // B: tile BK x BN
        #pragma unroll
        for (int idx = threadIdx.x; idx < BK * BN; idx += NUM_THREADS) {
            int r = idx / BN, c = idx % BN;
            Bs[r * LDB + c] = B_tile[(size_t)r * N + c];
        }
        __syncthreads();

        A_tile += BK;
        B_tile += (size_t)BK * N;

        #pragma unroll
        for (int k_step = 0; k_step < BK; k_step += WMMA_K) {
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, T, wmma::row_major> a_frag[FRAG_M];
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, T, wmma::row_major> b_frag[FRAG_N];

            #pragma unroll
            for (int i = 0; i < FRAG_M; i++)
                wmma::load_matrix_sync(a_frag[i],
                    &As[(warp_m_offset + i * WMMA_M) * LDA + k_step], LDA);
            #pragma unroll
            for (int j = 0; j < FRAG_N; j++)
                wmma::load_matrix_sync(b_frag[j],
                    &Bs[k_step * LDB + warp_n_offset + j * WMMA_N], LDB);

            #pragma unroll
            for (int i = 0; i < FRAG_M; i++)
                #pragma unroll
                for (int j = 0; j < FRAG_N; j++)
                    wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < FRAG_M; i++) {
        #pragma unroll
        for (int j = 0; j < FRAG_N; j++) {
            const int gr = block_row + warp_m_offset + i * WMMA_M;
            const int gc = block_col + warp_n_offset + j * WMMA_N;
            if (Fusion) {
                #pragma unroll
                for (int h = 0; h < c_frag[i][j].num_elements; h++){
                    c_frag[i][j].x[h] += (Acc)BIAS;
                    c_frag[i][j].x[h] = fmaxf(0.0f, c_frag[i][j].x[h]);
                    //c_frag[i][j].x[h] = (float)0.5 * c_frag[i][j].x[h] * (1 + std::tanh(std::sqrt(2/3.141593) * c_frag[i][j].x[h] + 0.044715 * std::pow(c_frag[i][j].x[h], 3)));
                }
            }
            if (gr < M && gc < N)
                wmma::store_matrix_sync(&C_batch[(size_t)gr * N + gc],
                                        c_frag[i][j], N, wmma::mem_row_major);
        }
    }
}


template <typename T, typename Acc>
double* gemm_tensor_staged_timed(const T* h_A, const T* h_B, Acc* h_C, int M, int N, int K, int Bsize, int n_reps, bool Fusion, bool Epl) {
    size_t bytesA = static_cast<size_t>(M) * K * Bsize * sizeof(T);
    size_t bytesB = static_cast<size_t>(K) * N * Bsize * sizeof(T);
    size_t bytesC = static_cast<size_t>(M) * N * Bsize * sizeof(Acc);

    const int BM = 32;
    const int BN = 32;
    const int BK = 32;
    const int WM = 16;
    const int WN = 16;

    T *d_A = nullptr, *d_B = nullptr;
    Acc *d_C = nullptr;
    double *times = new double[n_reps*3];
    CUDA_CHECK(cudaMalloc(&d_A, bytesA));
    CUDA_CHECK(cudaMalloc(&d_B, bytesB));
    CUDA_CHECK(cudaMalloc(&d_C, bytesC));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));
    int NTHREADS = (BM / WM) * (BN / WN) * 32;

    dim3 blockDim(NTHREADS);
    dim3 gridDim(N / BN, M / BM, Bsize);

    cudaFuncSetAttribute(
        tiled_mma_kernel<T, Acc, BM, BN, BK, WM, WN>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024
    );

    tiled_mma_kernel<T, Acc, BM, BN, BK, WM, WN><<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K, Bsize, Fusion);

    if (Epl){
        dim3 blockDim(16, 16, 1);
        dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
            (M + blockDim.y - 1) / blockDim.y,
            (Bsize + blockDim.z - 1) / blockDim.z);
        addBias<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize, (Acc)0.1);
        naiveReLU<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop, h2dStart, h2dStop, eteStart, eteStop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventCreate(&h2dStart));
    CUDA_CHECK(cudaEventCreate(&h2dStop));
    CUDA_CHECK(cudaEventCreate(&eteStart));
    CUDA_CHECK(cudaEventCreate(&eteStop));

    for (int r = 0; r < n_reps; ++r) {
        CUDA_CHECK(cudaEventRecord(eteStart));
        CUDA_CHECK(cudaMalloc(&d_A, bytesA));
        CUDA_CHECK(cudaMalloc(&d_B, bytesB));
        CUDA_CHECK(cudaMalloc(&d_C, bytesC));

        CUDA_CHECK(cudaEventRecord(h2dStart));
        CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaEventRecord(start));
        dim3 blockDim(NTHREADS);
        dim3 gridDim(N / BN, M / BM, Bsize);
        tiled_mma_kernel<T, Acc, BM, BN, BK, WM, WN><<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K, Bsize, Fusion);

        if (Epl){
            dim3 blockDim(16, 16, 1);
            dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
                (M + blockDim.y - 1) / blockDim.y,
                (Bsize + blockDim.z - 1) / blockDim.z);
            addBias<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize, (Acc)0.1);
            naiveReLU<Acc><<<gridDim, blockDim>>>(d_C, M, N, Bsize);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        CUDA_CHECK(cudaMemcpy(h_C, d_C, bytesC, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(h2dStop));
        CUDA_CHECK(cudaEventSynchronize(h2dStop));

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        CUDA_CHECK(cudaEventRecord(eteStop));
        CUDA_CHECK(cudaEventSynchronize(eteStop));

        float ms_total = 0;
        float h2dTotal = 0;
        float eteTotal = 0;

        CUDA_CHECK(cudaEventElapsedTime(&ms_total, start, stop));
        CUDA_CHECK(cudaEventElapsedTime(&h2dTotal, h2dStart, h2dStop));
        CUDA_CHECK(cudaEventElapsedTime(&eteTotal, eteStart, eteStop));

        times[r] = (double)ms_total;
        times[r+n_reps] = (double)h2dTotal;
        times[r+n_reps*2] = (double)eteTotal;
    }

    std::sort(times, times + n_reps);
    std::sort(times+n_reps, times+n_reps*2);
    std::sort(times+n_reps*2, times+n_reps*3);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(h2dStart));
    CUDA_CHECK(cudaEventDestroy(h2dStop));
    CUDA_CHECK(cudaEventDestroy(eteStart));
    CUDA_CHECK(cudaEventDestroy(eteStop));

    return times;
}

double gemm_tensor_tf32(const float* h_A, const float* h_B, float* h_C, int M, int N, int K, int Bsize, int n_reps, bool Fusion, bool Epl);

