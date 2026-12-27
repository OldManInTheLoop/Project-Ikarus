#define _XOPEN_SOURCE 700
#include <math.h>
#include <stdio.h>
#include <pthread.h>
#include <string.h>
#include <stdint.h>
typedef unsigned int uint;
#define WIDTH 16u
#define HOST_CHECK
#define __global
#define __kernel
static _Thread_local uint lane_id;
static pthread_barrier_t barrier;
static uint scratch[WIDTH];
static uint sum(uint x, uint end) {
    scratch[lane_id]=x;
    pthread_barrier_wait(&barrier);
    uint total=0;
    for(uint i=0;i<end;i++) total+=scratch[i];
    pthread_barrier_wait(&barrier);
    return total;
}
#define get_group_id(d) 0u
#define get_local_id(d) lane_id
#define sub_group_reduce_add(x) sum(x,WIDTH)
#define sub_group_scan_exclusive_add(x) sum(x,lane_id)
static uint as_uint(float x){uint y;memcpy(&y,&x,4);return y;}
static float as_float(uint x){float y;memcpy(&y,&x,4);return y;}
#include "../kernels/topk.cl"
static float scores[65536];
static uint first, result[513];
static void *run(void *arg){
    lane_id=(uint)(uintptr_t)arg;
    index_topk(scores,result+1,result,first,65536);
    return NULL;
}
int main(void){
    if(pthread_barrier_init(&barrier,NULL,WIDTH))return 1;
    while(fread(&first,4,1,stdin)==1){
        if(first>=262144 || fread(scores,4,65536,stdin)!=65536)return 2;
        pthread_t threads[WIDTH];
        for(uint i=0;i<WIDTH;i++)
            if(pthread_create(&threads[i],NULL,run,(void *)(uintptr_t)i))return 3;
        for(uint i=0;i<WIDTH;i++)pthread_join(threads[i],NULL);
        if(fwrite(result,4,513,stdout)!=513)return 4;
    }
    return pthread_barrier_destroy(&barrier);
}
