//---------------------------------------------------------------------
// Standard Libraries
//---------------------------------------------------------------------
#include <vector>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <filesystem>

//---------------------------------------------------------------------
// CUDA Libraries
//---------------------------------------------------------------------
#include <cub/cub.cuh>
#include <cuda_runtime.h>

//---------------------------------------------------------------------
// CSR Specific funtions & utilities
//---------------------------------------------------------------------
#include "cuda_bcc/cuda_csr.cuh"
#include "utility/cuda_utility.cuh"

//---------------------------------------------------------------------
// CUDA Kernels
//---------------------------------------------------------------------


int maxThreadsPerBlock = 1024;

__global__ 
void unpackPairs(
	const int64_t *d_edgelist, 
	int *d_U, int *d_V, 
	int* d_flags,
	long num_edges) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_edges) {
		int u = d_edgelist[idx] >> 32;
		int v = int(d_edgelist[idx] & 0xFFFFFFFFLL);

		// select all unique edges (u,v) where u > v
		if(u > v)
			d_flags[idx] = 1;

        // Extract the upper 32 bits
        d_U[idx] = u;
        // Extract the lower 32 bits, ensuring it's treated as a signed int
        d_V[idx] = v;  

    }
}

// CSR starts
__global__
void cal_offset(
	int no_of_vertices, 
	long no_of_edges, int* dir_U, long* offset) {

    // based on the assumption that the graph is connected and graph size is > 2
    long tid = (blockIdx.x * blockDim.x) + threadIdx.x;

    if(tid == 0) 
        offset[tid] = 0;

    if(tid == no_of_vertices) 
        offset[tid] = no_of_edges;

    if(tid < no_of_edges - 1) {
        
        if(dir_U[tid] != dir_U[tid + 1]) {

            int v = dir_U[tid + 1];
            offset[v] = tid + 1;
        }
    }
}  

void gpu_csr(
	long numEdges, uint64_t* d_edgelist, int numVert, //<-- input
	long* d_vertices, int* d_edges, int* d_U, int* d_V) { //<-- output
	
	long blocksPerGrid = (numEdges + maxThreadsPerBlock - 1) / maxThreadsPerBlock;
	
    d_vector<int> d_U_tmp(numEdges);
    d_vector<int> d_V_tmp(numEdges);
    d_vector<int> d_flags(numEdges, 0);
    
    d_vector<uint64_t> d_edgelist_tmp(numEdges);
	
    unpackPairs<<<blocksPerGrid, maxThreadsPerBlock>>>(
		d_edgelist, 
		d_U_tmp.get(), 
		d_V_tmp.get(),
		d_flags.get(), 
		numEdges);
	CUDA_CHECK(cudaDeviceSynchronize(), "Unpacking edgelist failed");

	// Launch the kernel with the myStream passed as the last argument
    cal_offset<<<numBlocks, maxThreadsPerBlock>>>(
		numvert, numEdges, d_U_tmp.get(), d_vertices);
    CUDA_CHECK(cudaGetLastError(), "cal_offset kernel launch failed");

    cub::DeviceSelect::Flagged(
        nullptr, 
        temp_storage_bytes,
        d_edgelist, 
        d_flags.get(),
        d_edgelist_tmp.get(), 
        num_selected,
        numEdges);
    CUDA_CHECK(cudaDeviceSynchronize(), "DeviceSelect for d_U failed");
    
    cub::DeviceSelect::Flagged(
        nullptr, 
        temp_storage_bytes,
        d_edgelist, 
        d_flags.get(), 
        d_edgelist_tmp.get(), 
        num_selected, 
        numEdges);

    CUDA_CHECK(cudaDeviceSynchronize(), "DeviceSelect for d_V failed");

    unpackPairs<<<blocksPerGrid, maxThreadsPerBlock>>>(
        d_edgelist_tmp.get(),
        d_U, 
        d_V, 
        d_flags.get(), 
        num_selected);
    CUDA_CHECK(cudaDeviceSynchronize(), "Unpacking selected edgelist failed");

}

// ====[ End of gpu_csr Code ]====