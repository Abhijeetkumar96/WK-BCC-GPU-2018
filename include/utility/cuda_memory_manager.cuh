#ifndef CUDA_MEMORY_MANAGER_H
#define CUDA_MEMORY_MANAGER_H

#include <cuda_runtime.h>

class cuda_memory_manager {
public:
    int num_vert;
    long num_edges;
    int k;

    int* d_flags = nullptr;
    // Constructor / Destructor
    cuda_memory_manager(int num_vert_, long num_edges_, int k_);
};

#endif // CUDA_MEMORY_MANAGER_H
