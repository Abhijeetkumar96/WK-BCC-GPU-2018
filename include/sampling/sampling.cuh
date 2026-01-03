#ifndef SAMPLING_CUH
#define SAMPLING_CUH

#include <vector>
#include <cuda_runtime.h>

/**
 * @brief Performs k-out sampling on a graph
 * 
 * @param d_row_offsets Device pointer to CSR row offsets
 * @param d_col_indices Device pointer to CSR column indices
 * @param n Number of vertices
 * @param m Number of edges
 * @param k Maximum number of edges to sample per vertex
 * @return Vector of sampled edges on host
 */
std::vector<long> k_out_sampling(int* d_row_offsets, int* d_col_indices, 
                                  int n, int m, int k);

#endif // SAMPLING_CUH
