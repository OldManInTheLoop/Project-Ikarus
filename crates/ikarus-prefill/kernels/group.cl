// #82. One work group. Each of 16 stripes owns a disjoint histogram.
// Order inside one expert is immaterial: the inverse scatter uses 8*row+rank.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256,1,1)))
kernel void prefill_group(global const uint *ids, global uint *perm,
                          global uint *offset, uint rows) {
    local uint bins[16*256], base[256];
    const uint i=get_local_id(0), stripe=i/16;
    for(uint t=0;t<16;t++) bins[256*t+i]=0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint j=i;j<8*rows;j+=256)
        atomic_inc(&bins[256*stripe+ids[j]]);
    barrier(CLK_LOCAL_MEM_FENCE);
    uint n=0;
    for(uint t=0;t<16;t++) n+=bins[256*t+i];
    base[i]=n;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint d=1;d<256;d*=2) {
        uint a=i>=d?base[i-d]:0;
        barrier(CLK_LOCAL_MEM_FENCE);
        base[i]+=a;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    uint start=base[i]-n;
    offset[i]=start;
    if(i==255)offset[256]=base[i];
    for(uint t=0;t<16;t++){
        uint cnt=bins[256*t+i];
        bins[256*t+i]=start;
        start+=cnt;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint j=i;j<8*rows;j+=256)
        perm[atomic_inc(&bins[256*stripe+ids[j]])]=j;
}
