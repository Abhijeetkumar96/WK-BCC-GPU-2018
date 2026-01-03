#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <vector>
#include <stdio.h>
#include "sampling/sampling.cuh"

#define DEBUG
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
void k_out_sampling(
    long* d_row_offsets, 
    uint64_t* d_edgelist,
    int n, 
    int m, 
    int k, 
    std::vector<uint64_t>& sampled_edges) {
    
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
    #define DEBUG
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

    cudaMalloc(&d_num_selected, sizeof(long));
    cudaMalloc(&d_out_edges, m * sizeof(uint64_t));
    cudaMemset(d_num_selected, 0, sizeof(long));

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
    cudaMalloc(&d_temp, temp_bytes);

    // Perform the selection
    cub::DeviceSelect::Flagged(
        d_temp, temp_bytes,
        d_edgelist,
        d_flags,
        d_out_edges,
        d_num_selected,
        m
    );
    cudaDeviceSynchronize();

    // Copy results back to host
    long h_num_selected = 0;
    cudaMemcpy(&h_num_selected, d_num_selected,
               sizeof(long), cudaMemcpyDeviceToHost);

    sampled_edges.resize(h_num_selected);
    cudaMemcpy(sampled_edges.data(), d_out_edges,
               h_num_selected * sizeof(uint64_t),
               cudaMemcpyDeviceToHost);
    
    // Free temporary device memory
    cudaFree(d_flags);
    cudaFree(d_out_edges);
    cudaFree(d_num_selected);
    cudaFree(d_temp);
}