#include "utility/cuda_memory_manager.cuh"
#include "utility/cuda_utility.cuh"

cuda_memory_manager::cuda_memory_manager(int num_vert_,
                                         long num_edges_,
                                         int k_)
    : num_vert(num_vert_),
      num_edges(num_edges_),
      k(k_)
      
{
    d_vector<int> d_flags(num_edges_, 0);
    
}
