#include <set>
#include <vector>
#include <string>
#include <chrono>
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <cuda_runtime.h>

#include "utility/connected_components.cuh"

__global__
void initialise(int* parent, int n) {
	int tid = blockDim.x * blockIdx.x + threadIdx.x;
	if(tid < n) {
		parent[tid] = tid;
	}
}

__global__ 
void hooking(
	long numEdges, 
	uint64_t* d_edgelist, 
	int* d_rep, 
	int* d_flag, 
	int itr_no) 
{
	long tid = blockDim.x * blockIdx.x + threadIdx.x;
	#ifdef DEBUG
		if(tid == 0) {
			printf("\nIteration number = %d", itr_no);
			printf("\nFlag inside kernel before start of iteration = %d", *d_flag);
		}
	#endif

	if(tid < numEdges) {
		
        uint64_t edge = d_edgelist[tid];
		int edge_u = edge >> 32;
		int edge_v = edge & 0xffffffffL;

		int comp_u = d_rep[edge_u];
		int comp_v = d_rep[edge_v];

		if(comp_u != comp_v) 
		{
			*d_flag = 1;
			int max = (comp_u > comp_v) ? comp_u : comp_v;
			int min = (comp_u < comp_v) ? comp_u : comp_v;

			if(itr_no%2) {
				d_rep[min] = max;
			}
			else { 
				d_rep[max] = min;
			}
		}
	}
}

__global__ 
void short_cutting(int n, int* d_parent) {
	int tid = blockDim.x * blockIdx.x + threadIdx.x;
	if(tid < n) {
		if(d_parent[tid] != tid) {
			d_parent[tid] = d_parent[d_parent[tid]];
		}
	}	
}

int connected_comp(
    long numEdges, 
    uint64_t* d_edgelist, 
    int numVert) {

	std::vector<int> host_rep(numVert);

    const long numThreads = 1024;
    int numBlocks = (numVert + numThreads - 1) / numThreads;

	int* d_flag;
	checkCudaError(cudaMalloc(&d_flag, sizeof(int)), "Unable to allocate flag value");
	auto start = std::chrono::high_resolution_clock::now();
	int* d_rep;
	checkCudaError(cudaMalloc(&d_rep, numVert*sizeof(int)), "Unable to allocate rep array");

	initialise<<<numBlocks, numThreads>>>(d_rep, numVert);
	cudaError_t err = cudaGetLastError();
	checkCudaError(err, "Error in launching initialise kernel");

	int flag = 1;
	int iteration = 0;

	const long numBlocks_hooking = (numEdges + numThreads - 1) / numThreads;
	const long numBlocks_updating_parent = (numVert + numThreads - 1) / numThreads;

	while(flag) {
		flag = 0;
		iteration++;
		checkCudaError(cudaMemcpy(d_flag, &flag, sizeof(int),cudaMemcpyHostToDevice), "Unable to copy the flag to device");

		hooking<<<numBlocks_hooking, numThreads>>> (numEdges, d_edgelist, d_rep, d_flag, iteration);
		err = cudaGetLastError();
		checkCudaError(err, "Error in launching hooking kernel");
		
		#ifdef DEBUG
			cudaMemcpy(host_rep.data(), d_rep, numVert * sizeof(int), cudaMemcpyDeviceToHost);
			// Printing the data
			std::cout << "\niteration num : "<< iteration << std::endl;
			std::cout << "d_rep : ";
			for (int i = 0; i < numVert; i++) {
			    std::cout << host_rep[i] << " ";
			}
			std::cout << std::endl;
		#endif

		for(int i = 0; i < std::ceil(std::log2(numVert)); ++i) {
			short_cutting<<<numBlocks_updating_parent, numThreads>>> (numVert, d_rep);
			err = cudaGetLastError();
			checkCudaError(err, "Error in launching short_cutting kernel");
		}

		checkCudaError(cudaMemcpy(&flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost), "Unable to copy back flag to host");
	}
	auto end = std::chrono::high_resolution_clock::now();
	auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    
	std::cout <<"cc took " << duration << " ms." << std::endl;
	std::cout <<"Number of iteration: " << iteration << std::endl;
	checkCudaError(cudaMemcpy(host_rep.data(), d_rep, numVert * sizeof(int), cudaMemcpyDeviceToHost), "Unable to copy back rep array");
	std::set<int> num_comp(host_rep.begin(), host_rep.end());

	std::cout <<"numComp = " << num_comp.size() << std::endl;

	return num_comp.size();
}
