#ifndef BCC_H
#define BCC_H

#include <vector>
int GPU_BiCC(long numEdges, uint64_t* d_edgelist, int numVert);
#endif // BCC_H