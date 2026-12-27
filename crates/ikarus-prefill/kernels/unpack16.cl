// Each lane owns 16 adjacent K values for one output column. Unpack the
// common header once and fetch contiguous nibbles or magnitude tables.
inline half16 k45x16(global const uchar *w,uint i,uint hi){
    w+=(i/256)*(144+32*hi);
    uint g=(i/32)%8,j=i%32;
    global const uchar *s=w+4;
    uint a=g<4?s[g]&63:(s[4+g]&15)|((s[g-4]>>6)<<4);
    uint b=g<4?s[g+4]&63:(s[4+g]>>4)|((s[g]>>6)<<4);
    uchar16 codes=(vload16(0,w+16+32*hi+32*(g/2)+j)>>(uchar)(4*(g%2)))&(uchar)15;
    if(hi)codes|=((vload16(0,w+16+j)>>(uchar)g)&(uchar)1)<<(uchar)4;
    return convert_half16_rte(convert_float16(codes)*(fp16le(w)*a)-fp16le(w+2)*b);
}
inline half16 iqx16(global const uchar *w,uint i,uint nb,global const uchar *lut){
    if(nb!=110 && nb!=66 && nb!=82){
        half16 v;
        #pragma unroll
        for(uint j=0;j<16;j++)v[j]=convert_half_rte(expert_value(w,i+j,lut,nb));
        return v;
    }
    w+=(i/256)*nb;
    uint g=i/32%8,s=i/8%32;
    float scale=fp16le(w);
    uchar16 mag;
    uint signs;
    if(nb==110){
        uint high=w[66+g]>>(2*(s%4));
        uchar4 code=vload4(0,w+2+2*s);
        #pragma unroll
        for(uint j=0;j<4;j++){
            uint id=code[j]+256*((high>>j)&1);
            for(uint z=0;z<4;z++)mag[4*j+z]=lut[15488+4*id+z];
        }
        signs=u16le(w+74+s);
        scale*=1+2*iq_nibble(w+106,g);
    }else if(nb==66){
        uint p=6+8*g;
        uint bits=u16le(w+p)|(u16le(w+p+2)<<16);
        scale*=(0.5f+(bits>>28))*0.25f;
        bits>>=(s%4)*7;
        signs=lut[bits&127]|(lut[(bits>>7)&127]<<8);
        uint at=2+8*g+s%4;
        mag=(uchar16)(vload8(0,lut+128+8*w[at]),vload8(0,lut+128+8*w[at+1]));
    }else{
        uint high=w[66+g]>>(2*(s%4));
        uint a=w[2+s]+256*(high&3),b=w[3+s]+256*((high>>2)&3);
        mag=(uchar16)(vload8(0,lut+6272+8*a),vload8(0,lut+6272+8*b));
        signs=u16le(w+34+s);
        scale*=(0.5f+iq_nibble(w+74,s/2))*0.25f;
    }
    int16 value=convert_int16(mag);
    int16 bit=(int16)(1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384,32768);
    return convert_half16_rte(convert_float16(select(value,-value,(bit&(int)signs)!=0))*scale);
}
