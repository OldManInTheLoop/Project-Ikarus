// CPU-only execution of unmodified OpenCL sources. Never select a GPU.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#define OK(call) do { cl_int rc=(call); if(rc){fprintf(stderr,"%s failed: %d\n",#call,rc);exit(1);} }while(0)
#define REQUIRE(x) do{if(!(x)){fprintf(stderr,"failed line %d: %s\n",__LINE__,#x);exit(1);}}while(0)
static cl_context ctx;
static cl_device_id dev;
static cl_command_queue queue;
static cl_program build(const char *path){
    FILE *file=fopen(path,"rb"); REQUIRE(file);
    char text[65536]; size_t size=fread(text,1,sizeof text,file);
    REQUIRE(size && size<sizeof text && !ferror(file)); fclose(file);
    cl_int e;
    const char *src=text;
    cl_program prog=clCreateProgramWithSource(ctx,1,&src,&size,&e); OK(e);
    e=clBuildProgram(prog,1,&dev,"-cl-std=CL2.0",NULL,NULL);
    if(e){
        char log[32768]={0};
        clGetProgramBuildInfo(prog,dev,CL_PROGRAM_BUILD_LOG,sizeof log,log,NULL);
        fprintf(stderr,"%s\n",log); OK(e);
    }
    return prog;
}
static cl_kernel load(const char *path,const char *name){
    cl_program prog=build(path);
    cl_int e;
    cl_kernel k=clCreateKernel(prog,name,&e);OK(e);
    OK(clReleaseProgram(prog));
    return k;
}
static void launch(cl_kernel k,cl_mem *p,cl_uint a,cl_uint b,size_t x,size_t y){
    for(int i=0;i<3;i++) OK(clSetKernelArg(k,i,sizeof(cl_mem),&p[i]));
    OK(clSetKernelArg(k,3,sizeof a,&a)); OK(clSetKernelArg(k,4,sizeof b,&b));
    size_t global[]={x,y},local[]={16,1};
    OK(clEnqueueNDRangeKernel(queue,k,2,NULL,global,local,0,NULL,NULL));
}
static void test(cl_kernel index,cl_kernel top,cl_uint first,cl_uint rows,int tie){
    cl_uint stride=((first+rows)/4+15)&~15u;
    size_t bytes[]={stride*128*4,rows*512*4,rows*stride*4,rows*512*4,rows*4};
    cl_mem buf[5];
    for(int i=0;i<5;i++){cl_int e;buf[i]=clCreateBuffer(ctx,CL_MEM_READ_WRITE,bytes[i],NULL,&e);OK(e);}
    float *k=calloc(1,bytes[0]), *q=calloc(1,bytes[1]), *s=malloc(bytes[2]);
    cl_uint *ids=malloc(bytes[3]),*counts=malloc(bytes[4]);REQUIRE(k&&q&&s&&ids&&counts);
    for(cl_uint i=0;i<stride;i++) k[(i/16)*2048+i%16]=tie?1.f:(float)(i+1);
    for(cl_uint r=0;r<rows;r++){
        q[r*512]=r+1; q[r*512+128]=-100; q[r*512+256]=2; q[r*512+384]=3;
    }
    OK(clEnqueueWriteBuffer(queue,buf[0],CL_TRUE,0,bytes[0],k,0,NULL,NULL));
    OK(clEnqueueWriteBuffer(queue,buf[1],CL_TRUE,0,bytes[1],q,0,NULL,NULL));
    launch(index,buf,first,rows,stride,(rows+3)/4);
    launch(top,buf+2,first,stride,rows*16,1);
    void *out[]={s,ids,counts};
    for(int i=2;i<5;i++) OK(clEnqueueReadBuffer(queue,buf[i],CL_TRUE,0,bytes[i],out[i-2],0,NULL,NULL));
    for(cl_uint r=0;r<rows;r++){
        cl_uint n=(first+r+1)/4, take=n<512?n:512;
        REQUIRE(counts[r]==take);
        for(cl_uint i=0;i<stride;i++){
            float expected=i>=n?-INFINITY:(float)((r+6)*(tie?1:i+1));
            REQUIRE(s[r*stride+i]==expected);
        }
        for(cl_uint j=0;j<take;j++) REQUIRE(ids[r*512+j]==(tie?j:n-take+j));
    }
    printf("first=%u rows=%u tie=%d scores, masks, counts and IDs exact\n",first,rows,tie);
    for(int i=0;i<5;i++)OK(clReleaseMemObject(buf[i]));
    free(k);free(q);free(s);free(ids);free(counts);
}
int main(void){
    cl_platform_id p; OK(clGetPlatformIDs(1,&p,NULL));
    OK(clGetDeviceIDs(p,CL_DEVICE_TYPE_CPU,1,&dev,NULL));
    cl_device_type type; OK(clGetDeviceInfo(dev,CL_DEVICE_TYPE,sizeof type,&type,NULL));
    REQUIRE(type==CL_DEVICE_TYPE_CPU);
    char name[256];OK(clGetDeviceInfo(dev,CL_DEVICE_NAME,sizeof name,name,NULL));puts(name);
    cl_int e;ctx=clCreateContext(NULL,1,&dev,NULL,NULL,&e);OK(e);
    queue=clCreateCommandQueueWithProperties(ctx,dev,NULL,&e);OK(e);
    cl_kernel index=load("kernels/index.cl","index_scores"), top=load("kernels/topk.cl","index_topk");
    test(index,top,0,7,0);
    test(index,top,2044,11,0);
    test(index,top,32736,32,1);
    test(index,top,262143,1,0);
    OK(clReleaseKernel(index));OK(clReleaseKernel(top));OK(clReleaseCommandQueue(queue));OK(clReleaseContext(ctx));
    return 0;
}
