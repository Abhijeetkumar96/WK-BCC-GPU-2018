#ifndef CUDA_CSR_H
#define CUDA_CSR_H

#include <cub/cub.cuh>
#include <cuda_runtime.h>

void gpu_csr(long numEdges, uint64_t* d_edgelist, const int& numVert);

#endif // CUDA_CSR_H