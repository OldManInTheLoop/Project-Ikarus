#define main check_index
#include "opencl.c"
#undef main
int main(void){
    cl_platform_id p; OK(clGetPlatformIDs(1,&p,NULL));
    OK(clGetDeviceIDs(p,CL_DEVICE_TYPE_CPU,1,&dev,NULL));
    cl_device_type type;OK(clGetDeviceInfo(dev,CL_DEVICE_TYPE,sizeof type,&type,NULL));REQUIRE(type==CL_DEVICE_TYPE_CPU);
    cl_int e;ctx=clCreateContext(NULL,1,&dev,NULL,NULL,&e);OK(e);
    queue=clCreateCommandQueueWithProperties(ctx,dev,NULL,&e);OK(e);
    unsigned char lut[33920];
    REQUIRE(fread(lut,1,sizeof lut,stdin)==sizeof lut);
    cl_mem table=clCreateBuffer(ctx,CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR,sizeof lut,lut,&e);OK(e);
    cl_program program=build("../kernels/dense.cl");
    char kind[16]; double peak=0.;int cases=0;
    while(fread(kind,1,16,stdin)==16){
        char name[32];snprintf(name,sizeof name,"prefill_%.15s",kind);
        cl_kernel kernel=clCreateKernel(program,name,&e);OK(e);
        cl_uint k,m,bytes;
        REQUIRE(fread(&k,4,1,stdin)==1 && fread(&m,4,1,stdin)==1 && fread(&bytes,4,1,stdin)==1);
        REQUIRE(k<=8192 && m<=16 && bytes<=16*8192*4);
        unsigned char *raw=malloc(bytes);float *x=malloc(k*m*4);float got[256];double ref[256];
        REQUIRE(fread(raw,1,bytes,stdin)==bytes && fread(x,4,k*m,stdin)==k*m && fread(ref,8,16*m,stdin)==16*m);
        cl_mem buffers[3];
        buffers[0]=clCreateBuffer(ctx,CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR,bytes,raw,&e);OK(e);
        buffers[1]=clCreateBuffer(ctx,CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR,k*m*4,x,&e);OK(e);
        buffers[2]=clCreateBuffer(ctx,CL_MEM_WRITE_ONLY,16*m*4,NULL,&e);OK(e);
        cl_uint argc; OK(clGetKernelInfo(kernel,CL_KERNEL_NUM_ARGS,sizeof argc,&argc,NULL));
        if(argc==6)OK(clSetKernelArg(kernel,5,sizeof table,&table));
        launch(kernel,buffers,k,m,16*16,(m+7)/8);
        OK(clEnqueueReadBuffer(queue,buffers[2],CL_TRUE,0,16*m*4,got,0,NULL,NULL));
        double worst=0.;
        for(unsigned i=0;i<16*m;i++){
            double err=fabs(got[i]-ref[i]);
            REQUIRE(isfinite(err));worst=fmax(worst,err);
            if(err>5e-5+2e-5*fabs(ref[i])){fprintf(stderr,"%s K=%u M=%u i=%u got=%g expected=%g\n",name,k,m,i,got[i],ref[i]);return 1;}
        }
        printf("%s K=%u M=%u max_abs=%.8g\n",name,k,m,worst);peak=fmax(peak,worst);cases++;
        for(int i=0;i<3;i++)OK(clReleaseMemObject(buffers[i]));
        OK(clReleaseKernel(kernel));free(x);free(raw);
    }
    REQUIRE(cases>0);printf("cases=%d peak=%.9g\n",cases,peak);
    OK(clReleaseProgram(program)); OK(clReleaseMemObject(table));
    OK(clReleaseCommandQueue(queue));OK(clReleaseContext(ctx));return 0;
}
