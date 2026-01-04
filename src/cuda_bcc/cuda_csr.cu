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

#define DEBUG

//---------------------------------------------------------------------
// CUDA Kernels
//---------------------------------------------------------------------
__global__ 
void unpackPairs(
	const uint64_t *d_edgelist, 
	int *d_U, int *d_V, 
	int* d_flags,
	long num_edges) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_edges) {
		int u = d_edgelist[idx] >> 32;
		int v = d_edgelist[idx] & 0xFFFFFFFFLL;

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

void gpu_csr(long numEdges, uint64_t* d_edgelist, const int& numVert) {
	
    std::cout << "From gpu-csr: numEdges: " << numEdges << ", numVert: " << numVert << std::endl;
    // two outputs: 
	// 1. csr representation of the graph
	d_vector<long> d_vertices(numVert + 1);
	d_vector<int> d_edges(numEdges);

	// 2. unique edgelist with u > v
	d_vector<int> d_U(numEdges);
	d_vector<int> d_V(numEdges);
    std::cout << "Generating CSR on GPU..." << std::endl;

    // 1.1. Unpack edgelist into two arrays
    d_vector<int> d_U_tmp(numEdges);
    d_vector<int> d_V_tmp(numEdges);

	long maxThreadsPerBlock = 1024;
	long blocksPerGrid = (numEdges + maxThreadsPerBlock - 1) / maxThreadsPerBlock;
	
    d_vector<int> d_flags(numEdges, 0);
    
    unpackPairs<<<blocksPerGrid, maxThreadsPerBlock>>>(
		d_edgelist, 
		d_U_tmp.get(), 
		d_V_tmp.get(),
		d_flags.get(), 
		numEdges);
	CUDA_CHECK(cudaDeviceSynchronize(), "Unpacking edgelist failed");

    #ifdef DEBUG
        d_flags.print("Flags after unpacking:");
        
        // print d_U_tmp and d_V_tmp
        std::vector<int> h_U_tmp(numEdges);
        std::vector<int> h_V_tmp(numEdges);
        
        CUDA_CHECK(cudaMemcpy(h_U_tmp.data(), d_U_tmp.get(),
            numEdges * sizeof(int),
            cudaMemcpyDeviceToHost), "Copying d_U_tmp to host failed");
        
        CUDA_CHECK(cudaMemcpy(h_V_tmp.data(), d_V_tmp.get(),
            numEdges * sizeof(int),
            cudaMemcpyDeviceToHost), "Copying d_V_tmp to host failed");
        
        std::cout << "\nUnpacked Edgelist (Before selecting unique edges):\n";
        for (size_t i = 0; i < h_U_tmp.size(); ++i) {
            std::cout << "(" << h_U_tmp[i] << ", " << h_V_tmp[i] << ") \n";
        }   
    #endif
        
    d_vector<uint64_t> d_edgelist_tmp(numEdges);

	// Launch the kernel to compute offsets
	long numBlocks = (numEdges + maxThreadsPerBlock - 1) / maxThreadsPerBlock;
    cal_offset<<<numBlocks, maxThreadsPerBlock>>>(
		numVert, numEdges, d_U_tmp.get(), d_vertices.get());
    CUDA_CHECK(cudaGetLastError(), "cal_offset kernel launch failed");

    // Select unique edges using CUB
    size_t temp_storage_bytes = 0;
    void* d_temp_storage = nullptr;
    d_vector<long> d_num_selected(1);
    
    cub::DeviceSelect::Flagged(
        nullptr, 
        temp_storage_bytes,
        d_edgelist, 
        d_flags.get(),
        d_edgelist_tmp.get(), 
        d_num_selected.get(),
        numEdges);
    CUDA_CHECK(cudaMalloc(&d_temp_storage, temp_storage_bytes), "Allocating temp storage failed");
    
    cub::DeviceSelect::Flagged(
        d_temp_storage, 
        temp_storage_bytes,
        d_edgelist, 
        d_flags.get(), 
        d_edgelist_tmp.get(), 
        d_num_selected.get(), 
        numEdges);

    CUDA_CHECK(cudaDeviceSynchronize(), "DeviceSelect failed");

    // Copy number of selected edges
    long h_num_selected = 0;
    CUDA_CHECK(cudaMemcpy(&h_num_selected, d_num_selected.get(), sizeof(long), cudaMemcpyDeviceToHost), "Copying num_selected failed");

    std::assert(h_num_selected == numEdges/2);
    std::cout << "Number of unique edges (u > v): " << h_num_selected << std::endl;
    
    d_vector<int> d_U(numEdges/2);
    d_vector<int> d_V(numEdges/2);

    // Unpack the selected edges
    long blocksPerGrid2 = (h_num_selected + maxThreadsPerBlock - 1) / maxThreadsPerBlock;
    unpackPairs<<<blocksPerGrid2, maxThreadsPerBlock>>>(
        d_edgelist_tmp.get(),
        d_U, 
        d_V, 
        d_flags.get(), 
        h_num_selected);
    CUDA_CHECK(cudaDeviceSynchronize(), "Unpacking selected edgelist failed");

    CUDA_CHECK(cudaFree(d_temp_storage), "Freeing temp storage failed");

    #ifdef DEBUG
        // print csr representation
		std::vector<long> h_vertices(numVert + 1);
		std::vector<int> h_edges(numEdges);

		CUDA_CHECK(cudaMemcpy(h_vertices.data(), d_vertices.get(),
			(numVert + 1) * sizeof(long),
			cudaMemcpyDeviceToHost), "Copying d_vertices to host failed");

		CUDA_CHECK(cudaMemcpy(h_edges.data(), d_edges.get(),
			numEdges * sizeof(int),
			cudaMemcpyDeviceToHost), "Copying d_edges to host failed");

		std::cout << "\nCSR Representation:\n";
		for (int i = 0; i < numVert; ++i) {
			std::cout << "Vertex " << i << ": ";
			for (long j = h_vertices[i]; j < h_vertices[i + 1]; ++j) {
				std::cout << h_edges[j] << " ";
			}
			std::cout << "\n";
		}

		// print unique edgelist
		std::vector<int> h_U(d_U.size());
		std::vector<int> h_V(d_V.size());

		CUDA_CHECK(cudaMemcpy(h_U.data(), d_U.get(),
			d_U.size() * sizeof(int),
			cudaMemcpyDeviceToHost), "Copying d_U to host failed");
		CUDA_CHECK(cudaMemcpy(h_V.data(), d_V.get(),
			d_V.size() * sizeof(int),
			cudaMemcpyDeviceToHost), "Copying d_V to host failed");
		std::cout << "\nUnique Edgelist (u > v):\n";
		for (size_t i = 0; i < d_U.size(); ++i) {
			std::cout << "(" << h_U[i] << ", " << h_V[i] << ") \n";
		}
	#endif

}

// ====[ End of gpu_csr Code ]====