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
        std::cerr << "Usage: " << argv[0] << " <input_file>" << std::endl;
        return EXIT_FAILURE;
    }

    try {
        std::string filename = argv[1];
        bool g_verbose = true;  // Set to true to enable verbose output
        
        std::cout << "\nReading " << get_file_extension(filename) << " file." << std::endl << std::endl;
        undirected_graph g(filename);

        int     num_vert    =   g.getNumVertices();
        long    num_edges   =   g.getNumEdges() / 2;

        std::cout << "Vertices: " << num_vert << std::endl;
        std::cout << "Edges: " << num_edges << std::endl;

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

        // Test k-out sampling
        std::cout << "\n\n========== K-OUT SAMPLING TEST ==========" << std::endl;
        int k = 5;  // Sample up to 5 edges per vertex
        std::cout << "Sampling up to " << k << " edges per vertex..." << std::endl;

    } catch (const std::runtime_error& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

// ====[ End of Main Code ]====