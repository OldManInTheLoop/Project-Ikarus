// Compile the original kernel against a CPU-only ICD. No default device fallback.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#define CHECK(x) do { int err=(x); if(err){fprintf(stderr,"%s: %d\n",#x,err);exit(2);} }while(0)
void run_cpu(size_t rows, const float *k, const float *v,unsigned char *packed,unsigned char *status){
    cl_platform_id platform;
    cl_device_id cpu;
    CHECK(clGetPlatformIDs(1,&platform,NULL));
    CHECK(clGetDeviceIDs(platform,CL_DEVICE_TYPE_CPU,1,&cpu,NULL));
    char name[256];
    CHECK(clGetDeviceInfo(cpu,CL_DEVICE_NAME,sizeof name,name,NULL));
    fprintf(stderr,"OpenCL CPU: %s\n",name);
    cl_int rc;
    cl_context ctx=clCreateContext(NULL,1,&cpu,NULL,NULL,&rc); CHECK(rc);
    cl_command_queue queue=clCreateCommandQueueWithProperties(ctx,cpu,NULL,&rc); CHECK(rc);
    char text[65536];
    FILE *file=fopen("kernels/kv4.cl","rb");
    if(!file) exit(1);
    size_t len=fread(text,1,sizeof text,file);
    if(len==sizeof text||ferror(file))exit(1);
    fclose(file);
    const char *src=text;
    cl_program prog=clCreateProgramWithSource(ctx,1,&src,&len,&rc);CHECK(rc);
    rc=clBuildProgram(prog,1,&cpu,"-cl-std=CL2.0 -cl-fp32-correctly-rounded-divide-sqrt",NULL,NULL);
    if(rc){
        char log[8192]={0};
        clGetProgramBuildInfo(prog,cpu,CL_PROGRAM_BUILD_LOG,sizeof log,log,NULL);
        fprintf(stderr,"%s\n",log);CHECK(rc);
    }
    cl_kernel kernel=clCreateKernel(prog,"ikv4_pack",&rc);CHECK(rc);
    size_t sizes[]={rows*2048,rows*2048,rows*528,rows*4};
    cl_mem buf[4];
    for(int i=0;i<4;i++){
        buf[i]=clCreateBuffer(ctx,CL_MEM_READ_WRITE,sizes[i],NULL,&rc);CHECK(rc);
        CHECK(clSetKernelArg(kernel,i,sizeof(cl_mem),&buf[i]));
    }
    CHECK(clEnqueueWriteBuffer(queue,buf[0],CL_TRUE,0,sizes[0],k,0,NULL,NULL));
    CHECK(clEnqueueWriteBuffer(queue,buf[1],CL_TRUE,0,sizes[1],v,0,NULL,NULL));
    size_t total=rows*64, local=64;
    CHECK(clEnqueueNDRangeKernel(queue,kernel,1,NULL,&total,&local,0,NULL,NULL));
    CHECK(clEnqueueReadBuffer(queue,buf[2],CL_TRUE,0,sizes[2],packed,0,NULL,NULL));
    CHECK(clEnqueueReadBuffer(queue,buf[3],CL_TRUE,0,sizes[3],status,0,NULL,NULL));
    for(int i=0;i<4;i++) CHECK(clReleaseMemObject(buf[i]));
    CHECK(clReleaseKernel(kernel)); CHECK(clReleaseProgram(prog));
    CHECK(clReleaseCommandQueue(queue)); CHECK(clReleaseContext(ctx));
}
