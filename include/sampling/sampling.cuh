#ifndef SAMPLING_CUH
#define SAMPLING_CUH

#include <vector>
#include <cuda_runtime.h>
#include "utility/cuda_memory_manager.cuh"
#include "utility/cuda_utility.cuh"
// ============================================================================
// Host Function: k-out Sampling Wrapper
// ============================================================================ 
uint64_t* k_out_sampling(
    long* d_row_offsets, 
    uint64_t* d_edgelist,
    int num_vert, 
    int num_edges, 
    int k, long& num_sampled_edges,
    cuda_memory_manager& bcc_mem);

#endif // SAMPLING_CUH
