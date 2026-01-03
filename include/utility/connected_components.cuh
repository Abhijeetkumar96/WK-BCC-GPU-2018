#ifndef CONNECTED_COMPONENTS_CUH
#define CONNECTED_COMPONENTS_CUH

#include <cuda_runtime.h>
#include <iostream>

/**
 * @brief Check CUDA error and print error message
 * 
 * @param err CUDA error code
 * @param msg Error message to print
 */
inline void checkCudaError(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA Error: " << msg << " - " << cudaGetErrorString(err) << std::endl;
        exit(EXIT_FAILURE);
    }
}

/**
 * @brief Compute connected components of a graph using GPU
 * 
 * @param numEdges Number of edges in the graph
 * @param d_edgelist Device pointer to edge list (uint64_t format: [src(32-bit) | dst(32-bit)])
 * @param numVert Number of vertices in the graph
 */
void connected_comp(
    long numEdges, 
    uint64_t* d_edgelist, 
    int numVert
);

#endif // CONNECTED_COMPONENTS_CUH
