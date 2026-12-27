// Single dispatch thread, one synchronous operation at a time. Host API intervals
// do not overlap. The device can already execute during the append call.
#define _POSIX_C_SOURCE 200809L
#include <level_zero/ze_api.h>
#include <time.h>
#include <assert.h>
#include <string.h>
static _Thread_local struct {
    unsigned long long count[2], append[2], wait[2], bytes;
    int pending;
} meter;
static unsigned long long now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1000000000ull+t.tv_nsec;
}
void reset_meter(void){memset(&meter,0,sizeof meter);}
void read_meter(unsigned long long out[7]){
    assert(!meter.pending);
    memcpy(out,meter.count,2*sizeof(*out));
    memcpy(out+2,meter.append,2*sizeof(*out));
    memcpy(out+4,meter.wait,2*sizeof(*out));
    out[6]=meter.bytes;
}
extern __typeof__(zeCommandListAppendLaunchKernel) __real_zeCommandListAppendLaunchKernel;
extern __typeof__(zeCommandListAppendMemoryCopy) __real_zeCommandListAppendMemoryCopy;
extern __typeof__(zeCommandListHostSynchronize) __real_zeCommandListHostSynchronize;
ze_result_t __wrap_zeCommandListAppendLaunchKernel(ze_command_list_handle_t l,ze_kernel_handle_t k,
 const ze_group_count_t *g, ze_event_handle_t e,uint32_t n,ze_event_handle_t *w){
    unsigned long long t=now();
    ze_result_t r=__real_zeCommandListAppendLaunchKernel(l,k,g,e,n,w);
    meter.append[0]+=now()-t;meter.count[0]++;meter.pending=1;return r;
}
ze_result_t __wrap_zeCommandListAppendMemoryCopy(ze_command_list_handle_t l,void *d,const void *s,
 size_t b,ze_event_handle_t e,uint32_t n,ze_event_handle_t *w){
    unsigned long long t=now();
    ze_result_t r=__real_zeCommandListAppendMemoryCopy(l,d,s,b,e,n,w);
    meter.append[1]+=now()-t;meter.count[1]++;meter.pending=2;meter.bytes+=b;return r;
}
ze_result_t __wrap_zeCommandListHostSynchronize(ze_command_list_handle_t l,uint64_t timeout){
    unsigned long long t=now();
    ze_result_t r=__real_zeCommandListHostSynchronize(l,timeout);
    if(meter.pending)meter.wait[meter.pending-1]+=now()-t;
    meter.pending=0;return r;
}
