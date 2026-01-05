#include <vector>
#include <string>
#include <random>
#include <chrono>
#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include "utility/cuda_utility.cuh"
#include "cuda_bcc/cuda_csr.cuh"
#include "cuda_bcc/bcc.cuh"
#include "utility/cuda_memory_manager.cuh"

// ====[ Start of cuda_bcc Code ]====
int GPU_BiCC(long numEdges, uint64_t* d_edgelist, int numVert, cuda_memory_manager& bcc_mem) {

	bool g_verbose = true;
	
	// print the sampled edges
	if (g_verbose) {
		CUDA_CHECK(cudaDeviceSynchronize(), "Synchronizing device failed before copying edgelist to host");
		std::vector<uint64_t> h_edgelist(numEdges);
		CUDA_CHECK(cudaMemcpy(h_edgelist.data(), d_edgelist,
								numEdges * sizeof(uint64_t),
								cudaMemcpyDeviceToHost), "Copying edgelist to host failed");

		std::cout << "\n Edges input to GPU_BiCC:\n";
		for (size_t i = 0; i < h_edgelist.size(); ++i) {
			uint64_t edge = h_edgelist[i];
			int u = edge >> 32;
			int v = edge & 0xffffffffL;
			std::cout << "(" << u << ", " << v << ") \n";
		}
		CUDA_CHECK(cudaDeviceSynchronize(), "Synchronizing device failed after copying edgelist to host");
	}
	
	std::cout << "\nGenerating CSR and unique edgelist...\n";
	// 1. csr representation of the graph
	d_vector<long> d_vertices(numVert + 1);
    d_vector<int> d_edges(numEdges);

    // 2. unique edgelist representation of the graph (u > v)
    d_vector<int> d_U(numEdges/2);
    d_vector<int> d_V(numEdges/2);
	
	gpu_csr(numEdges, d_edgelist, numVert, 
		d_vertices.get(), d_edges.get(), d_U.get(), d_V.get(), bcc_mem);

	#ifdef DEBUG
        // print csr representation
		std::vector<long> h_vertices(numVert + 1);
		std::vector<int> h_edges(numEdges);

		CUDA_CHECK(cudaMemcpy(h_vertices.data(), d_vertices,
			(numVert + 1) * sizeof(long),
			cudaMemcpyDeviceToHost), "Copying d_vertices to host failed");

		CUDA_CHECK(cudaMemcpy(h_edges.data(), d_edges,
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

		CUDA_CHECK(cudaMemcpy(h_U.data(), d_U,
			d_U.size() * sizeof(int),
			cudaMemcpyDeviceToHost), "Copying d_U to host failed");
		CUDA_CHECK(cudaMemcpy(h_V.data(), d_V,
			d_V.size() * sizeof(int),
			cudaMemcpyDeviceToHost), "Copying d_V to host failed");
		std::cout << "\nUnique Edgelist (u > v):\n";
		for (size_t i = 0; i < d_U.size(); ++i) {
			std::cout << "(" << h_U[i] << ", " << h_V[i] << ") \n";
		}
	#endif
	// run bfs

	// fundamental cycle traversal
	
	// label biconnected components

	return 0;
}


// ====[ End of cuda_bcc Code ]====