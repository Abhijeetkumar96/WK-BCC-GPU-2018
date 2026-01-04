#include <vector>
#include <string>
#include <random>
#include <chrono>
#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include "utility/cuda_utility.cuh"
#include "cuda_bcc/cuda_csr.cuh"
#include "cuda_bcc/bcc.cuh"

// ====[ Start of cuda_bcc Code ]====
int GPU_BiCC(long numEdges, uint64_t* d_edgelist, int numVert) {
	
	// two outputs: 
	// 1. csr representation of the graph
	d_vector<long> d_vertices(numVert + 1);
	d_vector<int> d_edges(numEdges);

	// 2. unique edgelist with u > v
	d_vector<int> d_U(numEdges/2);
	d_vector<int> d_V(numEdges/2);
	
	gpu_csr(
	numEdges, d_edgelist, numVert,
	d_vertices.get(), d_edges.get(), 
	d_U.get(), d_V.get()
	);
	bool g_verbose = true;
	if(g_verbose) {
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
	}

	// run bfs
	// fundamental cycle traversal
	// label biconnected components

	return 0;
}


// ====[ End of cuda_bcc Code ]====