#include "GPUNikolaev.h"
#include "GPUNikolaevMath.h"
#include <stdexcept>
#include <string>

struct NikolaevCudaField {
  __device__ static void Mul(uint64_t *r,uint64_t *a,uint64_t *b) { _ModMult(r,a,b); }
  __device__ static void Sqr(uint64_t *r,uint64_t *a) { _ModSqr(r,a); }
  __device__ static void Sub(uint64_t *r,uint64_t *a,uint64_t *b) { ModSub256(r,a,b); }
  __device__ static void Neg(uint64_t *r,uint64_t *a) {
    if(NikolaevMath::Zero(a)) NikolaevMath::Clear(r);
    else ModNeg256(r,a);
  }
};

__global__ void nikolaev_public_keys(uint64_t *scalars,uint64_t *table,uint64_t *points,size_t count) {
  size_t i = (size_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=count) return;
  uint64_t x[4],y[4],z[4];
  NikolaevMath::Multiply<NikolaevCudaField>(scalars+i*4,table,x,y,z);
  if(!NikolaevMath::Zero(z)) {
    uint64_t inv[5] = {z[0],z[1],z[2],z[3],0};
    uint64_t inv2[4],inv3[4];
    _ModInv(inv);
    _ModSqr(inv2,inv);
    _ModMult(inv3,inv2,inv);
    _ModMult(x,x,inv2);
    _ModMult(y,y,inv3);
  }
  for(int limb=0;limb<4;limb++) {
    points[i*8+limb]=x[limb];
    points[i*8+4+limb]=y[limb];
  }
}

static void NikolaevCudaCheck(cudaError_t status,const char *operation) {
  if(status != cudaSuccess)
    throw std::runtime_error(std::string("Nikolaev CUDA ")+operation+": "+cudaGetErrorString(status));
}

GPUNikolaev::GPUNikolaev(Secp256K1 *secp,int selectedDevice)
  : device(selectedDevice),table(NULL),input(NULL),output(NULL),capacity(0) {
  NikolaevCudaCheck(cudaSetDevice(device),"select device");
  std::vector<uint64_t> host = NikolaevGeneratorTable(secp);
  NikolaevCudaCheck(cudaMalloc((void **)&table,host.size()*sizeof(uint64_t)),"allocate generator table");
  cudaError_t status = cudaMemcpy(table,host.data(),host.size()*sizeof(uint64_t),cudaMemcpyHostToDevice);
  if(status != cudaSuccess) { cudaFree(table); table=NULL; }
  NikolaevCudaCheck(status,"upload generator table");
}

GPUNikolaev::~GPUNikolaev() {
  cudaSetDevice(device);
  if(table) cudaFree(table);
  if(input) cudaFree(input);
  if(output) cudaFree(output);
}

std::vector<Point> GPUNikolaev::Generate(const std::vector<Int> &scalars) {
  NikolaevCudaCheck(cudaSetDevice(device),"select device");
  size_t count=scalars.size();
  if(!count) return std::vector<Point>();
  if(count>capacity) {
    if(input) { cudaFree(input); input=NULL; }
    if(output) { cudaFree(output); output=NULL; }
    capacity=0;
    NikolaevCudaCheck(cudaMalloc((void **)&input,count*4*sizeof(uint64_t)),"allocate scalars");
    NikolaevCudaCheck(cudaMalloc((void **)&output,count*8*sizeof(uint64_t)),"allocate points");
    capacity=count;
  }
  std::vector<uint64_t> packed(count*4),result(count*8);
  for(size_t i=0;i<count;i++)
    for(int limb=0;limb<4;limb++) packed[i*4+limb]=scalars[i].bits64[limb];
  NikolaevCudaCheck(cudaMemcpy(input,packed.data(),packed.size()*sizeof(uint64_t),cudaMemcpyHostToDevice),"upload scalars");
  nikolaev_public_keys<<<(unsigned)((count+127)/128),128>>>(input,table,output,count);
  NikolaevCudaCheck(cudaGetLastError(),"launch sampler");
  NikolaevCudaCheck(cudaMemcpy(result.data(),output,result.size()*sizeof(uint64_t),cudaMemcpyDeviceToHost),"read points");
  std::vector<Point> points(count);
  for(size_t i=0;i<count;i++) {
    points[i].Clear();
    for(int limb=0;limb<4;limb++) {
      points[i].x.bits64[limb]=result[i*8+limb];
      points[i].y.bits64[limb]=result[i*8+4+limb];
    }
    if(!points[i].isZero()) points[i].z.SetInt32(1);
  }
  return points;
}
