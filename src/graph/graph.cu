#include <fstream>
#include <cassert>
#include <omp.h>
#include <cuda_runtime.h>

#include "graph/graph.cuh"
#include "utility/utility.hpp"
#include "utility/cuda_utility.cuh"

undirected_graph::undirected_graph(const std::string& filename) : filepath(filename) {
    try {
        auto start = std::chrono::high_resolution_clock::now();
        readGraphFile();
    }   
    catch (const std::runtime_error& e) {
            std::cerr << "Error: " << e.what() << std::endl;
            throw;
    }
}

void undirected_graph::readGraphFile() {
    if (!std::filesystem::exists(filepath)) {
        throw std::runtime_error("File does not exist: " + filepath.string());
    }

    std::string ext = filepath.extension().string();
    if (ext == ".edges" || ext == ".eg2" || ext == ".txt") {
        readEdgeList();
    }

    else if (ext == ".egr" || ext == ".bin" || ".csr") {
        readECLgraph();
    }
    else {
        throw std::runtime_error("Unsupported graph format: " + ext);
    }
}

void undirected_graph::readEdgeList() {
    // std::cout << "Reading edges file: " << getFilename() << std::endl;
    std::ifstream inFile(filepath);
    if (!inFile) {
        throw std::runtime_error("Error opening file: ");
    }
    inFile >> numVert >> numEdges;

    // Allocate host pinned memories
    size_t bytes = (numEdges/2) * sizeof(int);

    src = new int[numEdges/2];
    dest = new int[numEdges/2];

    long ctr = 0;
    std::vector<std::vector<int>> adjlist(numVert);
    int u, v;
    for(long i = 0; i < numEdges; ++i) {
        inFile >> u >> v;
        adjlist[u].push_back(v);
        if(u < v) {
            src[ctr] = u;
            dest[ctr] = v;
            ctr++;
        }
    }
    assert(ctr == numEdges/2);
    create_csr(adjlist);
}

void undirected_graph::readECLgraph() {
    // std::cout << "Reading ECL file: " << getFilename() << std::endl;

    std::ifstream inFile(filepath, std::ios::binary);
    if (!inFile) {
        throw std::runtime_error("Error opening file: ");
    }

    // Reading sizes
    size_t size;
    inFile.read(reinterpret_cast<char*>(&size), sizeof(size));
    vertices.resize(size);
    inFile.read(reinterpret_cast<char*>(&size), sizeof(size));
    edges.resize(size);

    // Reading data
    inFile.read(reinterpret_cast<char*>(vertices.data()), vertices.size() * sizeof(long));
    inFile.read(reinterpret_cast<char*>(edges.data()), edges.size() * sizeof(int));

    numVert = vertices.size() - 1;
    numEdges = edges.size();

    csr_to_coo();
}

void undirected_graph::print_CSR() {
    for (int i = 0; i < numVert; ++i) {
        std::cout << "Vertex " << i << " is connected to: ";
        for (int j = vertices[i]; j < vertices[i + 1]; ++j) {
            std::cout << edges[j] << " ";
        }
        std::cout << "\n";
    }
}

void undirected_graph::print_edgelist() {
    for(int i = 0; i < numEdges/2; ++i) {
        std::cout << "(" << src[i] << ", " << dest[i] << ") \n";
    }
    std::cout << std::endl;
}

void undirected_graph::create_csr(const std::vector<std::vector<int>>& adjlist) {
    vertices.push_back(edges.size());
    for (int i = 0; i < numVert; i++) {
        edges.insert(edges.end(), adjlist[i].begin(), adjlist[i].end());
        vertices.push_back(edges.size());
    }

    long max_degree = 0;
}

void undirected_graph::csr_to_coo() {

    size_t bytes = (numEdges) * sizeof(uint64_t);

    edgelist.resize(numEdges);

    long ctr = 0;

    for (int i = 0; i < numVert; ++i) {
        for (long j = vertices[i]; j < vertices[i + 1]; ++j) {    
            src  = i;
            dest = edges[j];
            edgelist[ctr++] = (long)u << 32  | ( (long)v & 0xffffffffL );
        }
    }    

    assert(ctr == numEdges);
}

undirected_graph::~undirected_graph() {
}