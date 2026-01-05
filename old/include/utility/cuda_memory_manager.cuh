#ifndef CUDA_MEMORY_MANAGER_H
#define CUDA_MEMORY_MANAGER_H

#include <cuda_runtime.h>
#include <cstdint>

class cuda_memory_manager {
public:
    int num_vert;
    long num_edges;
    int k;

    int* d_flags = nullptr;
    uint64_t* d_out_edges = nullptr;
    uint64_t* d_out_edges_dup = nullptr;
    uint64_t* d_out_edges_unique = nullptr;
    int* d_U_tmp = nullptr;
    // uint64_t* d_edgelist_tmp = nullptr;

    // Constructor / Destructor
    cuda_memory_manager(int num_vert_, long num_edges_, int k_);
    ~cuda_memory_manager();
};

#endif // CUDA_MEMORY_MANAGER_H
