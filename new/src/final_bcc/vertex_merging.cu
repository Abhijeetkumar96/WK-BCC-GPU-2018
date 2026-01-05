#include "final_bcc/vertex_merging.cuh"
#include "cuda_utility.cuh"

void vertex_merging(int org_num_vert, gpu_bcc& g_bcc_ds, uint64_t* d_edgelist, long org_num_edges) {
    int numVert = g_bcc_ds.numVert;
    int* d_imp_bcc_num = g_bcc_ds.d_imp_bcc_num;
    
    g_verbose = true;
    // print original BCC numbers
    if(g_verbose) {
        std::cout << "Original BCC numbers before vertex merging:" << std::endl;
        kernelPrintArray(d_imp_bcc_num, org_num_vert);
    }
}