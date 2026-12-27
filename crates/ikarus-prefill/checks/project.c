#define main check_index
#include "opencl.c"
#undef main
static cl_program matrices;
static cl_mem tables;
static int calls;
static cl_kernel recurrent,attention;
void start_cpu(const unsigned char *lut){
    cl_platform_id platform;OK(clGetPlatformIDs(1,&platform,NULL));
    OK(clGetDeviceIDs(platform,CL_DEVICE_TYPE_CPU,1,&dev,NULL));
    cl_device_type type;OK(clGetDeviceInfo(dev,CL_DEVICE_TYPE,sizeof type,&type,NULL));
    REQUIRE(type==CL_DEVICE_TYPE_CPU);
    cl_int e;
    ctx=clCreateContext(NULL,1,&dev,NULL,NULL,&e);OK(e);
    queue=clCreateCommandQueueWithProperties(ctx,dev,NULL,&e);OK(e);
    matrices=build("../kernels/dense.cl");
    tables=clCreateBuffer(ctx,CL_MEM_COPY_HOST_PTR|CL_MEM_READ_ONLY,33920,(void*)lut,&e);OK(e);
}
void project_cpu(const char *name,const unsigned char *w,size_t bytes,const float *x,float *y,cl_uint m,cl_uint n,cl_uint k){
    cl_int e;
    cl_kernel kernel=clCreateKernel(matrices,name,&e);OK(e);
    cl_mem b[3];
    b[0]=clCreateBuffer(ctx,CL_MEM_COPY_HOST_PTR|CL_MEM_READ_ONLY,bytes,(void*)w,&e);OK(e);
    b[1]=clCreateBuffer(ctx,CL_MEM_COPY_HOST_PTR|CL_MEM_READ_ONLY,(size_t)m*k*4,(void*)x,&e);OK(e);
    b[2]=clCreateBuffer(ctx,CL_MEM_WRITE_ONLY,(size_t)m*n*4,NULL,&e);OK(e);
    cl_uint count; OK(clGetKernelInfo(kernel,CL_KERNEL_NUM_ARGS,sizeof count,&count,NULL));
    if(count==6)OK(clSetKernelArg(kernel,5,sizeof tables,&tables));
    launch(kernel,b,k,m,(size_t)n*16,(m+7)/8);
    OK(clEnqueueReadBuffer(queue,b[2],CL_TRUE,0,(size_t)m*n*4,y,0,NULL,NULL));
    for(int j=0;j<3;j++)OK(clReleaseMemObject(b[j]));
    OK(clReleaseKernel(kernel));
    calls++;
}
void stop_cpu(void){
    if(attention){OK(clReleaseKernel(attention));attention=NULL;}
    if(recurrent){OK(clReleaseKernel(recurrent));recurrent=NULL;}
    OK(clReleaseMemObject(tables));OK(clReleaseProgram(matrices));
    OK(clReleaseCommandQueue(queue));OK(clReleaseContext(ctx));
    printf("Intel CPU-OpenCL projections=%d\n",calls);
}

void gdn_cpu(float *state,const float *packed,float *output,cl_uint rows){
    REQUIRE(rows>0 && rows<=32);
    if(!recurrent)recurrent=load("../kernels/gdn.cl","prefill_gdn");
    cl_mem b[3];cl_int e;
    b[0]=clCreateBuffer(ctx,CL_MEM_COPY_HOST_PTR|CL_MEM_READ_WRITE,524288*4,state,&e);OK(e);
    b[1]=clCreateBuffer(ctx,CL_MEM_COPY_HOST_PTR|CL_MEM_READ_ONLY,rows*8256*4,(void*)packed,&e);OK(e);
    b[2]=clCreateBuffer(ctx,CL_MEM_WRITE_ONLY,rows*4096*4,NULL,&e);OK(e);
    for(int i=0;i<3;i++)OK(clSetKernelArg(recurrent,i,sizeof(cl_mem),b+i));
    cl_uint stride=8256;
    OK(clSetKernelArg(recurrent,3,4,&rows));OK(clSetKernelArg(recurrent,4,4,&stride));
    size_t global[]={1024,32},local[]={128,1};
    OK(clEnqueueNDRangeKernel(queue,recurrent,2,NULL,global,local,0,NULL,NULL));
    OK(clEnqueueReadBuffer(queue,b[0],CL_TRUE,0,524288*4,state,0,NULL,NULL));
    OK(clEnqueueReadBuffer(queue,b[2],CL_TRUE,0,rows*4096*4,output,0,NULL,NULL));
    for(int i=0;i<3;i++)OK(clReleaseMemObject(b[i]));
}
void qsa_cpu(const float *q,const unsigned char *history,float *output,cl_uint rows,cl_uint stride){
    REQUIRE(rows>0 && rows<=32);
    if(!attention)attention=load("../kernels/qsa.cl","prefill_qsa");
    cl_mem b[3];cl_int e;
    b[0]=clCreateBuffer(ctx,CL_MEM_COPY_HOST_PTR|CL_MEM_READ_ONLY,rows*8192*4,(void*)q,&e);OK(e);
    b[1]=clCreateBuffer(ctx,CL_MEM_COPY_HOST_PTR|CL_MEM_READ_ONLY,rows*stride,(void*)history,&e);OK(e);
    b[2]=clCreateBuffer(ctx,CL_MEM_WRITE_ONLY,rows*4096*4,NULL,&e);OK(e);
    launch(attention,b,rows,stride,256,rows);
    OK(clEnqueueReadBuffer(queue,b[2],CL_TRUE,0,rows*4096*4,output,0,NULL,NULL));
    for(int i=0;i<3;i++)OK(clReleaseMemObject(b[i]));
}
