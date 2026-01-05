//---------------------------------------------------------------------
// Standard Libraries
//---------------------------------------------------------------------
#include <iostream>  
#include <random>
#include <string>
#include <filesystem>
#include <cstdlib>

//---------------------------------------------------------------------
// Graph data-structure
//---------------------------------------------------------------------
#include "graph/graph.cuh"

//---------------------------------------------------------------------
// Sampling utilities
//---------------------------------------------------------------------
#include "sampling/sampling.cuh"

//---------------------------------------------------------------------
// BiConnected Components Utilities
//---------------------------------------------------------------------
#include "utility/connected_components.cuh" 
#include "cuda_bcc/bcc.cuh"

//---------------------------------------------------------------------
// Utility Functions
//---------------------------------------------------------------------
std::string get_file_extension(const std::string& filename) {
    size_t dot_pos = filename.find_last_of(".");
    if (dot_pos == std::string::npos) {
        return "";
    }
    return filename.substr(dot_pos + 1);
}

//---------------------------------------------------------------------
// Main
//---------------------------------------------------------------------
int main(int argc, char* argv[]) {
    std::ios_base::sync_with_stdio(false);

    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <input_file> [k]" << std::endl;
        std::cerr << "  <input_file>  : Path to the graph file" << std::endl;
        std::cerr << "  [k]           : Max edges per vertex to sample (default: 2)" << std::endl;
        return EXIT_FAILURE;
    }

    try {
        std::string filename = argv[1];
        int k = 2;  // Default value
        
        // Parse optional k parameter
        if (argc >= 3) {
            try {
                k = std::stoi(argv[2]);
                if (k <= 0) {
                    std::cerr << "Error: k must be a positive integer" << std::endl;
                    return EXIT_FAILURE;
                }
            } catch (const std::exception& e) {
                std::cerr << "Error: Invalid k value - " << e.what() << std::endl;
                return EXIT_FAILURE;
            }
        }
        
        bool g_verbose = false;  // Set to true to enable verbose output
        
        std::cout << "\nReading " << get_file_extension(filename) << " file." << std::endl << std::endl;
        undirected_graph g(filename);

        int     num_vert    =   g.getNumVertices();
        long    num_edges   =   g.getNumEdges();

        std::cout << "Vertices: " << num_vert << std::endl;
        std::cout << "Edges: " << num_edges / 2 << std::endl;

        if (g_verbose) {
            std::cout << "\n\nOutputting CSR representation: \n";
            g.print_CSR();

            std::cout << "\n\nEdgeList:\n";
            g.print_edgelist();

            // print the exact csr arrays (offset and edges)
            std::cout << "\nVertices array: \n";
            const auto& vertices = g.getVertices();
            for (size_t i = 0; i < vertices.size(); ++i) {
                std::cout << vertices[i] << " ";        
            }
            std::cout << "\n\nEdges array: \n";
            const auto& edges = g.getEdges();
            for (size_t i = 0; i < edges.size(); ++i) {
                std::cout << edges[i] << " ";
            }
        }

        // copy vertices and edges to device
        long* d_row_offsets = nullptr;
        int*  d_col_indices = nullptr;  

        CUDA_CHECK(cudaMalloc(&d_row_offsets, (num_vert + 1) * sizeof(long)), "Allocating d_row_offsets failed");
        CUDA_CHECK(cudaMemcpy(d_row_offsets, g.getVertices().data(),
                              (num_vert + 1) * sizeof(long),
                              cudaMemcpyHostToDevice), "Copying to d_row_offsets failed");  
        
        CUDA_CHECK(cudaMalloc(&d_col_indices, num_edges * sizeof(int)), "Allocating d_col_indices failed");
        CUDA_CHECK(cudaMemcpy(d_col_indices, g.getEdges().data(),
                              num_edges * sizeof(int),
                              cudaMemcpyHostToDevice), "Copying to d_col_indices failed");  

        uint64_t* d_edgelist = nullptr;
        CUDA_CHECK(cudaMalloc(&d_edgelist, num_edges * sizeof(uint64_t)), "Allocating d_edgelist failed");
        CUDA_CHECK(cudaMemcpy(d_edgelist, g.getEdgeList().data(),
                              num_edges * sizeof(uint64_t),
                              cudaMemcpyHostToDevice), "Copying to d_edgelist failed");  

        // Test k-out sampling
        std::cout << "\n\n========== K-OUT SAMPLING TEST ==========" << std::endl;
        std::cout << "Sampling up to " << k << " edges per vertex..." << std::endl;

        // input: d_row_offsets, d_col_indices, num_vert, num_edges, k
        // output: sampled edges on device
        long num_sampled_edges = 0;
        cuda_memory_manager bcc_mem(num_vert, num_edges, k);
        k_out_sampling(
            d_row_offsets, 
            d_edgelist,
            num_vert, 
            num_edges, 
            k, num_sampled_edges, bcc_mem);
        
        uint64_t* sampled_edges = bcc_mem.d_out_edges_unique;
        
        // print the sampled edges
        if (g_verbose) {
            std::vector<uint64_t> h_sampled_edges(num_edges);
            CUDA_CHECK(cudaMemcpy(h_sampled_edges.data(), sampled_edges,
                                  num_sampled_edges * sizeof(uint64_t),
                                  cudaMemcpyDeviceToHost), "Copying sampled edges to host failed");

            std::cout << "\nSampled Edges:\n";
            for (size_t i = 0; i < h_sampled_edges.size(); ++i) {
                uint64_t edge = h_sampled_edges[i];
                int u = edge >> 32;
                int v = edge & 0xffffffffL;
                std::cout << "(" << u << ", " << v << ") \n";
            }
        }
        
        // Connected Components
        std::cout << "\n\n========== CONNECTED COMPONENTS TEST ==========" << std::endl;
        int num_cc = connected_comp(num_edges, sampled_edges, num_vert);
        if(num_cc > 1)
            std::cout << "The sampled graph is disconnected with " << num_cc << " connected components." << std::endl;

        GPU_BiCC(num_edges, sampled_edges, num_vert, bcc_mem);

    } catch (const std::runtime_error& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

// ====[ End of Main Code ]====