// Input [M,K], native GGUF W [N,K], Y [M,N]. Each subgroup reuses
// unpacked weights for eight rows and handles partial final tiles explicitly.
inline uint u16le(__global const uchar *b){return (uint)b[0] | ((uint)b[1]<<8);}
inline float fp16le(__global const uchar *b){
    uint x=u16le(b), e=(x>>10)&31, frac=x&1023;
    if(e==0)return (x&32768 ? -1.0f:1.0f)*(float)frac*0x1p-24f;
    return as_float(((x&32768)<<16) | ((e==31?255:e+112)<<23) | (frac<<13));
}
inline float bf16(__global const uchar *w,uint k){return as_float(u16le(w+2*k)<<16);}
inline float fp32(__global const uchar *w,uint k){return ((__global const float*)w)[k];}
inline float q8(__global const uchar *w,uint k){
    w+=34*(k/32);
    return fp16le(w)*(float)as_char(w[2+k%32]);
}
inline float q45(__global const uchar *w,uint k,uint high){
    w+=(144+high*32)*(k/256);
    const uint g=(k/32)%8,j=k%32;
    const __global uchar *s=w+4;
    const uint a=g<4?s[g]&63:(s[4+g]&15)|((s[g-4]>>6)<<4);
    const uint b=g<4?s[g+4]&63:(s[4+g]>>4)|((s[g]>>6)<<4);
    uint code=(w[16+high*32+32*(g/2)+j]>>(4*(g%2)))&15;
    if(high)code|=((w[16+j]>>g)&1)<<4;
    return fp16le(w)*a*code-fp16le(w+2)*b;
}
inline float q4(__global const uchar *w,uint k){return q45(w,k,0);}
inline float q5(__global const uchar *w,uint k){return q45(w,k,1);}
inline float q6(__global const uchar *w,uint k){
    w+=210*(k/256);
    const uint h=k/128%2,g=k/32%4,j=k%32;
    const uint lo=(w[h*64+(g%2)*32+j]>>(4*(g/2)))&15;
    const uint hi=(w[128+h*32+j]>>(2*g))&3;
    const int code=(int)(lo|(hi<<4))-32;
    return fp16le(w+208)*as_char(w[192+(k/16)%16])*code;
}
__constant char iq4_table[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
inline float iq4(__global const uchar *w,uint k){
    w+=136*(k/256);
    const uint g=k/32%8,j=k%32;
    const uint lo=(w[4+g/2]>>(4*(g%2)))&15;
    const uint hi=(u16le(w+2)>>(2*g))&3;
    const uint code=(w[8+g*16+j%16]>>(4*(j/16)))&15;
    return fp16le(w)*((int)(lo|(hi<<4))-32)*iq4_table[code];
}
#define DENSE(TYPE,NE,NB) \
__attribute__((intel_reqd_sub_group_size(16))) \
__attribute__((reqd_work_group_size(16,1,1))) \
__kernel void prefill_##TYPE(__global const uchar *weights,__global const float *x, \
  __global float *out,uint k,uint rows){ \
  const uint lane=get_local_id(0),n=get_group_id(0),r0=get_group_id(1)*8; \
  const uint width=get_num_groups(0); \
  const __global uchar *w=weights+(size_t)n*(k/NE)*NB; \
  float accum[8]={0}; \
  for(uint i=lane;i<k;i+=16){ \
    float v=TYPE(w,i); \
    _Pragma("unroll") \
    for(uint j=0;j<8;j++)if(r0+j<rows)accum[j]=fma(v,x[(r0+j)*k+i],accum[j]); \
  } \
  _Pragma("unroll") \
  for(uint j=0;j<8;j++){ \
    float sum=sub_group_reduce_add(accum[j]); \
    if(lane==0 && r0+j<rows)out[(size_t)(r0+j)*width+n]=sum; \
  } \
}
DENSE(bf16,1,2)
DENSE(fp32,1,4)
DENSE(q8,32,34)
DENSE(q4,256,144)
DENSE(q5,256,176)
DENSE(q6,256,210)
DENSE(iq4,256,136)

// Each launch receives a single expert's W slice and gathered token rows.
// Table offsets match ikarus_decode::pack_iq_tables_le (33920 bytes).
inline uint iq_nibble(__global const uchar *p,uint i){return (p[i/2]>>(4*(i%2)))&15;}
inline float expert_value(__global const uchar *w,uint k,__global const uchar *lut,uint bytes){
    w+=(k/256)*bytes;
    const uint i=k/8%32,g=i/4,j=i%4,l=k%8;
    if(bytes==56){
        uint high=iq_nibble(w+32,i);
        uint idx=w[i]+256*(high&7);
        uint bits=0;
        #pragma unroll
        for(uint b=0;b<4;b++)bits|=(w[49+2*b]>>4)<<(4*b);
        uint sc=(u16le(w+48+2*(i/8))>>(3*((i/2)%4)))&7;
        float v=(float)as_char(lut[17536+idx*8+l])+((high&8)?-0.125f:0.125f);
        uint exp=(bits>>10)&31;
        float d=exp==0?(float)(bits&1023)*0x1p-24f:as_float(((exp==31?255:exp+112)<<23)|((bits&1023)<<13));
        return (bits&32768?-d:d)*(2*sc+1)*v;
    }
    uint sign,mag;
    float d=fp16le(w);
    if(bytes==66 || bytes==98){
        uint pos=bytes==66?6+8*g:66+4*g;
        uint pack=u16le(w+pos)|(u16le(w+pos+2)<<16);
        sign=lut[(pack>>(7*j))&127];
        d*=(0.5f+(float)(pack>>28))*(bytes==66?0.25f:0.5f);
        mag=bytes==66?lut[128+8*w[2+8*g+j]+l]:lut[14464+4*w[2+2*i+l/4]+l%4];
    }else if(bytes==74){
        uint code=u16le(w+2+2*i);
        sign=lut[code>>9];
        mag=lut[2176+8*(code&511)+l];
        d*=(0.5f+iq_nibble(w+66,i/2))*0.25f;
    }else if(bytes==82){
        uint code=w[2+i]+256*((w[66+g]>>(2*j))&3);
        sign=w[34+i];mag=lut[6272+8*code+l];
        d*=(0.5f+iq_nibble(w+74,i/2))*0.25f;
    }else{
        uint sub=2*i+l/4;
        uint code=w[2+sub]+256*((w[66+g]>>(sub%8))&1);
        sign=w[74+i];mag=lut[15488+4*code+l%4];
        d*=1+2*iq_nibble(w+106,g);
    }
    return ((sign>>l)&1?-d:d)*(float)mag;
}
#define EXPERT(TYPE,NB) \
__attribute__((intel_reqd_sub_group_size(16))) \
__attribute__((reqd_work_group_size(16,1,1))) \
__kernel void prefill_##TYPE(__global const uchar *weights,__global const float *x, \
 __global float *out,uint k,uint rows,__global const uchar *lut){ \
    uint lane=get_local_id(0),n=get_group_id(0),r0=get_group_id(1)*8; \
    const __global uchar *w=weights+(size_t)n*(k/256)*NB; \
    float acc[8]={0}; \
    for(uint i=lane;i<k;i+=16){ \
        float v=expert_value(w,i,lut,NB); \
        _Pragma("unroll") \
        for(uint j=0;j<8;j++)if(r0+j<rows)acc[j]=fma(v,x[(r0+j)*k+i],acc[j]); \
    } \
    _Pragma("unroll") \
    for(uint j=0;j<8;j++){ \
        float sum=sub_group_reduce_add(acc[j]); \
        if(!lane && r0+j<rows)out[(size_t)(r0+j)*get_num_groups(0)+n]=sum; \
    } \
}
EXPERT(iq1m,56)
EXPERT(iq2xxs,66)
EXPERT(iq2xs,74)
EXPERT(iq2s,82)
EXPERT(iq3xxs,98)
EXPERT(iq3s,110)
