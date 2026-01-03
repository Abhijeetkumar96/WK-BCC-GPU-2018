#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <vector>
#include <stdio.h>
#include "sampling/sampling.cuh"

// #define DEBUG
// ============================================================================
// CUDA Kernel: k-out Sampling
// ============================================================================
__global__ 
void k_out_sampling_kernel(
    long* row_offsets, 
    int* flags, 
    int n, int k) {
    
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;

    int start = row_offsets[v];
    int end   = row_offsets[v + 1];

    int deg  = end - start;
    int take = (deg < k) ? deg : k;

    // Mark first 'take' edges as selected
    for (int i = 0; i < take; ++i) {
        flags[start + i] = 1;
    }
}

// ============================================================================
// Host Function: k-out Sampling Wrapper
// ============================================================================
uint64_t* k_out_sampling(
    long* d_row_offsets, 
    uint64_t* d_edgelist,
    int n, 
    int m, 
    int k, long& num_sampled_edges) {
    
    // Allocate device memory for flags
    int* d_flags = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flags, m * sizeof(int)), "Allocating d_flags failed");
    CUDA_CHECK(cudaMemset(d_flags, 0, m * sizeof(int)), "Initializing d_flags failed");

    // Launch kernel to mark selected edges
    int blockSize = 1024;
    int gridSize = (n + blockSize - 1) / blockSize;
    
    k_out_sampling_kernel<<<gridSize, blockSize>>>(
        d_row_offsets, d_flags, n, k
    );
    CUDA_CHECK(cudaDeviceSynchronize(), "k_out_sampling_kernel launch failed");

    // print the flag array for debugging
    #ifdef DEBUG
        std::vector<int> h_flags(m);
        cudaMemcpy(h_flags.data(), d_flags, m * sizeof(int), cudaMemcpyDeviceToHost);
        std::cout << "Flags array: \n"; 
        for (int i = 0; i < m; ++i) {
            std::cout << h_flags[i] << " ";
        }
        std::cout << std::endl;
    #endif

    // Allocate device memory for output
    long* d_num_selected = nullptr;
    uint64_t* d_out_edges = nullptr;
    void* d_temp = nullptr;

    CUDA_CHECK(cudaMalloc(&d_num_selected, sizeof(long)), "Allocating d_num_selected failed");
    CUDA_CHECK(cudaMalloc(&d_out_edges, m * sizeof(uint64_t)), "Allocating d_out_edges failed");
    CUDA_CHECK(cudaMemset(d_num_selected, 0, sizeof(long)), "Initializing d_num_selected failed");


    // print the input and output edgelist for debugging
    #ifdef DEBUG
        std::vector<uint64_t> h_edgelist(m);
        cudaMemcpy(h_edgelist.data(), d_edgelist, m * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        std::cout << "Input Edgelist: \n"; 
        for (int i = 0; i < m; ++i) {
            uint64_t edge = h_edgelist[i];
            std::cout << "u: " << (edge >> 32) << ", v: " << (edge & 0xFFFFFFFF) << std::endl;
        }
        std::cout << std::endl;
    #endif  

    // Determine temporary storage requirements
    size_t temp_bytes = 0;
    cub::DeviceSelect::Flagged(
        d_temp, temp_bytes,
        d_edgelist,
        d_flags,
        d_out_edges,
        d_num_selected,
        m
    );

    // Allocate temporary storage
    CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes), "Allocating d_temp failed");

    // Perform the selection
    cub::DeviceSelect::Flagged(
        d_temp, temp_bytes,
        d_edgelist,
        d_flags,
        d_out_edges,
        d_num_selected,
        m
    );
    CUDA_CHECK(cudaDeviceSynchronize(), "Device synchronization failed");

    // Copy results back to host
    long h_num_selected = 0;
    CUDA_CHECK(cudaMemcpy(&h_num_selected, d_num_selected,
               sizeof(long), cudaMemcpyDeviceToHost), "Copying d_num_selected to host failed");

    std::cout << "Number of sampled edges: " << h_num_selected << std::endl;

    std::vector<uint64_t> sampled_edges(h_num_selected);
    CUDA_CHECK(cudaMemcpy(sampled_edges.data(), d_out_edges,
               h_num_selected * sizeof(uint64_t),
               cudaMemcpyDeviceToHost), "Copying d_out_edges to host failed");

    #ifdef DEBUG
        for(auto &edge : sampled_edges) 
            std::cout << "u: " << (edge >> 32) << ", v: " << (edge & 0xFFFFFFFF) << std::endl;
        std::cout << std::endl;
    #endif

    // Free temporary device memory
    CUDA_CHECK(cudaFree(d_flags), "Freeing d_flags failed");
    CUDA_CHECK(cudaFree(d_num_selected), "Freeing d_num_selected failed");
    CUDA_CHECK(cudaFree(d_temp), "Freeing d_temp failed");
    
    num_sampled_edges = h_num_selected;
    return d_out_edges;
}