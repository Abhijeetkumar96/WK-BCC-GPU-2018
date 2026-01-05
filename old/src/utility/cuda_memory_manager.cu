#include "utility/cuda_memory_manager.cuh"
#include "utility/cuda_utility.cuh"

cuda_memory_manager::cuda_memory_manager(int num_vert_,
                                         long num_edges_,
                                         int k_)
    : num_vert(num_vert_),
      num_edges(num_edges_),
      k(k_)
      
{
    // allocate device memory for flags
    CUDA_CHECK(cudaMalloc(&d_flags, num_edges_ * sizeof(int)), "Allocating d_flags failed");
    // initialize flags to 0
    CUDA_CHECK(cudaMemset(d_flags, 0, num_edges_ * sizeof(int)), "Initializing d_flags failed");    

	CUDA_CHECK(cudaMalloc(&d_out_edges, num_edges * sizeof(uint64_t)), "Allocating d_out_edges failed");
	CUDA_CHECK(cudaMalloc(&d_out_edges_dup, 2 * k * num_vert * sizeof(uint64_t)), "Allocating d_out_edges_dup failed");       

	CUDA_CHECK(cudaMalloc(&d_out_edges_unique, num_edges * sizeof(uint64_t)), "Allocating d_out for unique edges failed");        
    CUDA_CHECK(cudaMalloc(&d_U_tmp, num_edges * sizeof(int)), "Allocating d_U_tmp failed");
    // CUDA_CHECK(cudaMalloc(&d_edgelist_tmp, num_edges * sizeof(uint64_t)), "Allocating d_edgelist_tmp failed");
}

cuda_memory_manager::~cuda_memory_manager() {
	if (d_flags) 
    CUDA_CHECK(cudaFree(d_flags), "Freeing d_flags failed");
	CUDA_CHECK(cudaFree(d_out_edges), "Freeing d_out_edges failed");
}