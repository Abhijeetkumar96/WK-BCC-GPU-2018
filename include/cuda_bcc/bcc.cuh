#ifndef BCC_H
#define BCC_H

#include <vector>
#include "utility/cuda_memory_manager.cuh"

int GPU_BiCC(long numEdges, uint64_t* d_edgelist, int numVert, cuda_memory_manager& bcc_mem);
#endif // BCC_H