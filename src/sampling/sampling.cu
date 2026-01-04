#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <vector>
#include <stdio.h>
#include "sampling/sampling.cuh"

// #define DEBUG

__global__ 
void duplicate_edges_kernel(
    const uint64_t* d_out_edges,
    uint64_t* d_out_edges_dup,
    int num_edges) {

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_edges) return;

    uint64_t e = d_out_edges[tid];

    uint32_t u = e >> 32;
    uint32_t v = e & 0xFFFFFFFFu;

    // original (u, v)
    d_out_edges_dup[2 * tid] =
        (static_cast<uint64_t>(u) << 32) | v;

    // duplicate (v, u)
    d_out_edges_dup[2 * tid + 1] =
        (static_cast<uint64_t>(v) << 32) | u;
}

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

void remove_duplicates(
    // input:
    uint64_t* d_edges, long& num_edges,
    // output:
    uint64_t*& d_out, long& h_num_unique) {
    size_t temp_storage_bytes = 0;    
    void* temp_ptr = nullptr;

    cudaError_t status;
    status = cub::DeviceRadixSort::SortKeys(
        temp_ptr, temp_storage_bytes,
        d_edges, d_edges,
        num_edges
    );
    CUDA_CHECK(status, "Cub DeviceRadixSort::SortKeys temp storage allocation failed");
    CUDA_CHECK(cudaMalloc(&temp_ptr, temp_storage_bytes), "Allocating temp storage for SortKeys failed");
    status = cub::DeviceRadixSort::SortKeys(
        temp_ptr, temp_storage_bytes,
        d_edges, d_edges,
        num_edges
    );
    CUDA_CHECK(status, "Cub DeviceRadixSort::SortKeys failed");
    CUDA_CHECK(cudaFree(temp_ptr), "Freeing temp storage for SortKeys failed");
    
    // Now remove duplicates
    CUDA_CHECK(cudaMalloc(&d_out, num_edges * sizeof(uint64_t)), "Allocating d_out for unique edges failed");        
    long* d_num_unique = nullptr;
    
    CUDA_CHECK(cudaMalloc(&d_num_unique, sizeof(long)), "Allocating d_num_unique failed");        
    CUDA_CHECK(cudaMemset(d_num_unique, 0, sizeof(long)), "Initializing d_num_unique failed");  
    
    status = cub::DeviceSelect::Unique(
        nullptr, temp_storage_bytes,
        d_edges,
        d_out,
        d_num_unique,
        num_edges
    );
    
    CUDA_CHECK(status, "Cub DeviceSelect::Unique temp storage allocation failed");
    CUDA_CHECK(cudaMalloc(&temp_ptr, temp_storage_bytes), "Allocating temp storage for Unique failed");
    
    status = cub::DeviceSelect::Unique(
        temp_ptr, temp_storage_bytes,
        d_edges,
        d_out,
        d_num_unique,
        num_edges
    );
    CUDA_CHECK(status, "Cub DeviceSelect::Unique failed");
    CUDA_CHECK(cudaFree(temp_ptr), "Freeing temp storage for Unique failed");   
    // Copy back the number of unique edges
    h_num_unique = 0;
    CUDA_CHECK(cudaMemcpy(&h_num_unique, d_num_unique,
               sizeof(long), cudaMemcpyDeviceToHost), "Copying d_num_unique to host failed");
    
    // Copy back the unique edges
    CUDA_CHECK(cudaMemcpy(d_edges, d_out,
               h_num_unique * sizeof(uint64_t),
               cudaMemcpyDeviceToDevice), "Copying unique edges back to d_edges failed");
    num_edges = h_num_unique;
    CUDA_CHECK(cudaFree(d_num_unique), "Freeing d_num_unique failed");
    return;
}

// ============================================================================
// k-out Sampling: 
// input: edgelist and an integer k
// @param input: d_row_offsets Device pointer to row offsets
// d_row_offsets: to know the start and end of each vertex's edges
// so that I can sample up to k edges per vertex
// @param input:  d_edgelist Device pointer to edge list (uint64_t format: [src(32-bit) | dst(32-bit)])
// @param input:  num_vert Number of vertices
// @param input:  num_edges Number of edges
// @param input:  k Number of edges to sample per vertex
// output: sampled edges on device containing duplicates
// e.g. For (0,1), I have (1, 0) as well.
// ============================================================================
uint64_t* k_out_sampling(
    long* d_row_offsets, 
    uint64_t* d_edgelist,
    int num_vert, 
    int num_edges, 
    int k, long& num_sampled_edges) {
    
    // Allocate device memory for flags
    int* d_flags = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flags, num_edges * sizeof(int)), "Allocating d_flags failed");
    CUDA_CHECK(cudaMemset(d_flags, 0, num_edges * sizeof(int)), "Initializing d_flags failed");

    // Launch kernel to mark selected edges
    int blockSize = 1024;
    int gridSize = (num_vert + blockSize - 1) / blockSize;
    
    k_out_sampling_kernel<<<gridSize, blockSize>>>(
        d_row_offsets, d_flags, num_vert, k
    );
    CUDA_CHECK(cudaDeviceSynchronize(), "k_out_sampling_kernel launch failed");

    // print the flag array for debugging
    #ifdef DEBUG
        std::vector<int> h_flags(num_edges);
        cudaMemcpy(h_flags.data(), d_flags, num_edges * sizeof(int), cudaMemcpyDeviceToHost);
        std::cout << "Flags array: \n"; 
        for (int i = 0; i < num_edges; ++i) {
            std::cout << h_flags[i] << " ";
        }
        std::cout << std::endl;
    #endif

    // Allocate device memory for output
    long* d_num_selected = nullptr;
    uint64_t* d_out_edges = nullptr;
    void* d_temp = nullptr;

    CUDA_CHECK(cudaMalloc(&d_num_selected, sizeof(long)), "Allocating d_num_selected failed");
    CUDA_CHECK(cudaMalloc(&d_out_edges, num_edges * sizeof(uint64_t)), "Allocating d_out_edges failed");
    CUDA_CHECK(cudaMemset(d_num_selected, 0, sizeof(long)), "Initializing d_num_selected failed");


    // print the input and output edgelist for debugging
    #ifdef DEBUG
        std::vector<uint64_t> h_edgelist(num_edges);
        cudaMemcpy(h_edgelist.data(), d_edgelist, num_edges * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        std::cout << "Input Edgelist: \n"; 
        for (int i = 0; i < num_edges; ++i) {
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
        num_edges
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
        num_edges
    );
    CUDA_CHECK(cudaDeviceSynchronize(), "Device synchronization failed");

    // Copy back the actual number of edges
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

    // d_out_edges now contains the sampled edges
    // create duplicates as well
    // e.g. For (0,1), I have (1, 0) as well.
    uint64_t* d_out_edges_dup = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out_edges_dup, 2 * k * num_vert * sizeof(uint64_t)), "Allocating d_out_edges_dup failed");       

    gridSize = (h_num_selected + blockSize - 1) / blockSize;
    duplicate_edges_kernel<<<gridSize, blockSize>>>(
        d_out_edges,
        d_out_edges_dup,
        h_num_selected
    );
    CUDA_CHECK(cudaDeviceSynchronize(), "duplicate_edges_kernel launch failed");        

    h_num_selected = h_num_selected * 2;

    // Remove duplicates from d_out_edges_dup
    uint64_t* d_out_edges_unique = nullptr;
    long h_num_unique = 0;
    remove_duplicates(d_out_edges_dup, h_num_selected, d_out_edges_unique, h_num_unique);

    // Free temporary device memory
    CUDA_CHECK(cudaFree(d_flags), "Freeing d_flags failed");
    CUDA_CHECK(cudaFree(d_num_selected), "Freeing d_num_selected failed");
    CUDA_CHECK(cudaFree(d_temp), "Freeing d_temp failed");
    CUDA_CHECK(cudaFree(d_out_edges), "Freeing d_out_edges failed");

    num_sampled_edges = h_num_unique;
    return d_out_edges_unique;
}