#ifndef SAMPLING_CUH
#define SAMPLING_CUH

#include <vector>
#include <cuda_runtime.h>
#include "utility/cuda_utility.cuh"
// ============================================================================
// Host Function: k-out Sampling Wrapper
// ============================================================================ 
void k_out_sampling(
    long* d_row_offsets, 
    uint64_t* d_edgelist,
    int n, 
    int m, 
    int k, 
    std::vector<uint64_t>& sampled_edges);

#endif // SAMPLING_CUH
