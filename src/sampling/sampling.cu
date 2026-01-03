#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <vector>
#include <stdio.h>
#include "sampling/sampling.cuh"

// ============================================================================
// CUDA Kernel: k-out Sampling
// ============================================================================
__global__ 
void k_out_sampling_kernel(int* row_offsets, int* col_indices, int* flags, 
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
std::vector<long> k_out_sampling(int* d_row_offsets, int* d_col_indices, 
                                  int n, int m, int k) {
    
    // Allocate device memory for flags
    int* d_flags = nullptr;
    cudaMalloc(&d_flags, m * sizeof(int));
    cudaMemset(d_flags, 0, m * sizeof(int));

    // Launch kernel to mark selected edges
    int blockSize = 256;
    int gridSize = (n + blockSize - 1) / blockSize;
    k_out_sampling_kernel<<<gridSize, blockSize>>>(
        d_row_offsets, d_col_indices, d_flags, n, k
    );
    cudaDeviceSynchronize();

    // Allocate device memory for output
    int* d_num_selected = nullptr;
    long* d_out_edges = nullptr;
    void* d_temp = nullptr;

    cudaMalloc(&d_num_selected, sizeof(int));
    cudaMalloc(&d_out_edges, m * sizeof(long));
    cudaMemset(d_num_selected, 0, sizeof(int));

    // Determine temporary storage requirements
    size_t temp_bytes = 0;
    cub::DeviceSelect::Flagged(
        d_temp, temp_bytes,
        d_col_indices,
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
        d_col_indices,
        d_flags,
        d_out_edges,
        d_num_selected,
        m
    );
    cudaDeviceSynchronize();

    // Copy results back to host
    int h_num_selected = 0;
    cudaMemcpy(&h_num_selected, d_num_selected,
               sizeof(int), cudaMemcpyDeviceToHost);

    std::vector<long> h_out_edges(h_num_selected);
    cudaMemcpy(h_out_edges.data(), d_out_edges,
               h_num_selected * sizeof(long),
               cudaMemcpyDeviceToHost);

    // Print results
    printf("\nSelected edges (%d out of %d):\n", h_num_selected, m);
    for (int i = 0; i < h_num_selected && i < 10; ++i) {
        printf("Edge %d\n", h_out_edges[i]);
    }
    if (h_num_selected > 10) {
        printf("... and %d more edges\n", h_num_selected - 10);
    }

    // Cleanup
    cudaFree(d_flags);
    cudaFree(d_out_edges);
    cudaFree(d_num_selected);
    cudaFree(d_temp);

    return h_out_edges;
}