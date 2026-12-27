// Scalar execution of the exact kernel body with simulated OpenCL work-item IDs.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
typedef unsigned int uint;
#define __global
#define __kernel
#define HOST_CHECK
#define fma fmaf
#define fmax fmaxf
#define min(a,b) ((a)<(b)?(a):(b))
static uint ids[2], global_width;
#define get_global_id(d) ids[d]
#define get_group_id(d) (ids[d] / ((d) == 0 ? 16u : 1u))
#define get_local_id(d) (ids[d] % ((d) == 0 ? 16u : 1u))
#define get_global_size(d) global_width
#include "../kernels/index.cl"

int main(void) {
    uint args[3];
    if (fread(args,sizeof(uint),3,stdin)!=3) return 1;
    uint first=args[0], rows=args[1];
    global_width=args[2];
    if (first>=262144 || !rows || rows>32 || first+rows>262144 ||
        !global_width || global_width%16 || global_width>65536) return 2;
    float *k=malloc(global_width*128*sizeof(float)), *q=malloc(rows*512*sizeof(float));
    float *out=malloc(rows*global_width*sizeof(float));
    if (!k || !q || !out) return 3;
    if (fread(k,sizeof(float),global_width*128,stdin)!=global_width*128 ||
        fread(q,sizeof(float),rows*512,stdin)!=rows*512) return 4;
    for(ids[1]=0;ids[1]<(rows+3)/4;ids[1]++)
        for(ids[0]=0;ids[0]<global_width;ids[0]++)
            index_scores(k,q,out,first,rows);
    if (fwrite(out,sizeof(float),rows*global_width,stdout)!=rows*global_width) return 5;
    free(out);free(q);free(k);
    return 0;
}
