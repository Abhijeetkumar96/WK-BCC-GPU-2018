#ifndef CUDA_CSR_H
#define CUDA_CSR_H

#include <cub/cub.cuh>
#include <cuda_runtime.h>

void gpu_csr(long numEdges, uint64_t* d_edgelist, const int& numVert,
            long* d_vertices,
            int* d_edges,
            int* d_U,
            int* d_V);

#endif // CUDA_CSR_H