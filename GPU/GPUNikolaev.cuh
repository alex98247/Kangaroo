// The classic PTX helpers define Load(r,a); keep it away from checkpoint methods.
#pragma push_macro("Load")
#undef Load
#include "GPUNikolaev.h"
#include "GPUNikolaevMath.h"
#include "GPUNikolaevState.h"
#include <stdexcept>
#include <string>
#include <memory>

struct NikolaevCudaField {
  __device__ static void Inv(uint64_t *r,uint64_t *a) {
    uint64_t value[5]={a[0],a[1],a[2],a[3],0};
    _ModInv(value); NikolaevMath::Copy(r,value);
  }
  __device__ static void Mul(uint64_t *r,uint64_t *a,uint64_t *b) { _ModMult(r,a,b); }
  __device__ static void Sqr(uint64_t *r,uint64_t *a) { _ModSqr(r,a); }
  __device__ static void Sub(uint64_t *r,uint64_t *a,uint64_t *b) { ModSub256(r,a,b); }
  __device__ static void Negate(uint64_t *r,uint64_t *a) {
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

__global__ void nikolaev_seed_walks(NikolaevDevice::State *states,
    NikolaevDevice::Seed *seeds,unsigned count,NikolaevDevice::Config *config,
    uint64_t *table,NikolaevDevice::Result *results) {
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=count) return;
  const NikolaevDevice::Seed &seed=seeds[i];
  NikolaevDevice::Start<NikolaevCudaField>(states[seed.index],seed,*config,table,results[seed.index]);
}

__global__ void nikolaev_walks(NikolaevDevice::State *states,unsigned count,
    NikolaevDevice::Config *config,unsigned dpBits,unsigned steps,
    NikolaevDevice::Result *results) {
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=count) return;
  NikolaevDevice::State &state=states[i];
  NikolaevDevice::Result &result=results[i];
  for(unsigned step=0;step<steps && !state.restart;step++)
    NikolaevDevice::Advance<NikolaevCudaField>(state,*config,dpBits,result);
  result.restart=state.restart;
}

struct GPUNikolaevWalk::Device {
  int id;
  size_t capacity;
  NikolaevDevice::State *states;
  NikolaevDevice::Config *config;
  NikolaevDevice::Seed *seeds;
  NikolaevDevice::Result *results;
  uint64_t *table;
  explicit Device(int device) : id(device),capacity(0),states(NULL),config(NULL),seeds(NULL),results(NULL),table(NULL) {}
  ~Device() {
    cudaSetDevice(id);
    if(states) cudaFree(states);
    if(config) cudaFree(config);
    if(seeds) cudaFree(seeds);
    if(results) cudaFree(results);
    if(table) cudaFree(table);
  }
};

GPUNikolaevWalk::GPUNikolaevWalk(const NikolaevWalkConfig &config,uint64_t seed,int device,
                               unsigned lanes,unsigned steps)
  : NikolaevWalk(config,seed,lanes),backend(NULL),batchSteps(steps),resident(false) {
  if(!steps || steps>256) throw std::invalid_argument("Nikolaev CUDA batch must contain 1..256 steps");
  std::unique_ptr<Device> data(new Device(device));
  NikolaevCudaCheck(cudaSetDevice(device),"select walk device");
  cudaDeviceProp properties;
  NikolaevCudaCheck(cudaGetDeviceProperties(&properties,device),"query walk device");
  std::vector<uint64_t> table=NikolaevGeneratorTable(config.secp);
  NikolaevDevice::Config packed=PackNikolaevConfig(config);
  NikolaevCudaCheck(cudaMalloc((void**)&data->table,table.size()*sizeof(uint64_t)),"allocate walk generator table");
  NikolaevCudaCheck(cudaMemcpy(data->table,table.data(),table.size()*sizeof(uint64_t),cudaMemcpyHostToDevice),"upload walk generator table");
  NikolaevCudaCheck(cudaMalloc((void**)&data->config,sizeof(packed)),"allocate walk parameters");
  NikolaevCudaCheck(cudaMemcpy(data->config,&packed,sizeof(packed),cudaMemcpyHostToDevice),"upload walk parameters");
  printf("Nikolaev CUDA device %d: %s, up to %u steps/batch\n",device,properties.name,steps);
  backend=data.release();
}

GPUNikolaevWalk::~GPUNikolaevWalk() { delete backend; }

void GPUNikolaevWalk::Step(unsigned dpBits) {
  if(dpBits>59) throw std::invalid_argument("Invalid Nikolaev CUDA DP bits");
  NikolaevCudaCheck(cudaSetDevice(backend->id),"select walk device");
  const unsigned count=(unsigned)states.size();
  if(!resident) {
    if(backend->capacity!=count) {
      if(backend->states) { cudaFree(backend->states); backend->states=NULL; }
      if(backend->seeds) { cudaFree(backend->seeds); backend->seeds=NULL; }
      if(backend->results) { cudaFree(backend->results); backend->results=NULL; }
      backend->capacity=0;
      NikolaevCudaCheck(cudaMalloc((void**)&backend->states,count*sizeof(NikolaevDevice::State)),"allocate walks");
      NikolaevCudaCheck(cudaMalloc((void**)&backend->seeds,count*sizeof(NikolaevDevice::Seed)),"allocate walk seeds");
      NikolaevCudaCheck(cudaMalloc((void**)&backend->results,count*sizeof(NikolaevDevice::Result)),"allocate walk results");
      backend->capacity=count;
    }
    std::vector<NikolaevDevice::State> packed(count);
    for(unsigned i=0;i<count;i++) packed[i]=PackNikolaevState(states[i]);
    NikolaevCudaCheck(cudaMemcpy(backend->states,packed.data(),count*sizeof(packed[0]),cudaMemcpyHostToDevice),"upload walks and cycle histories");
    resident=true;
  }
  std::vector<NikolaevDevice::Seed> seeds;
  for(unsigned i=0;i<count;i++) if(states[i].restart) {
    Int distance=SampleStart(states[i].type);
    NikolaevDevice::Seed seed;
    seed.index=i;
    for(unsigned limb=0;limb<4;limb++) seed.distance[limb]=distance.bits64[limb];
    seeds.push_back(seed);
  }
  NikolaevCudaCheck(cudaMemset(backend->results,0,count*sizeof(NikolaevDevice::Result)),"clear walk results");
  if(!seeds.empty()) {
    NikolaevCudaCheck(cudaMemcpy(backend->seeds,seeds.data(),seeds.size()*sizeof(seeds[0]),cudaMemcpyHostToDevice),"upload new seed coefficients");
    nikolaev_seed_walks<<<(unsigned)((seeds.size()+127)/128),128>>>(backend->states,backend->seeds,
      (unsigned)seeds.size(),backend->config,backend->table,backend->results);
    NikolaevCudaCheck(cudaGetLastError(),"launch walk seeds");
  }
  nikolaev_walks<<<(count+127)/128,128>>>(backend->states,count,backend->config,dpBits,batchSteps,backend->results);
  NikolaevCudaCheck(cudaGetLastError(),"launch DP walks");
  std::vector<NikolaevDevice::Result> results(count);
  // Blocking copy completes both kernels before the CPU consumes traps or saves.
  NikolaevCudaCheck(cudaMemcpy(results.data(),backend->results,count*sizeof(results[0]),cudaMemcpyDeviceToHost),"read DP walk results");
  traps.clear();
  for(unsigned i=0;i<count;i++) {
    const auto &result=results[i];
    if(result.count>2 || result.restart>1) throw std::runtime_error("Invalid Nikolaev CUDA result");
    states[i].restart=result.restart!=0;
    operations+=result.operations; dead+=result.dead; this->seeds+=result.seeds; escapes+=result.escapes;
    for(unsigned j=0;j<result.count;j++) traps.push_back(UnpackNikolaevTrap(result.traps[j]));
  }
}

void GPUNikolaevWalk::Synchronize() {
  if(!resident) return;
  NikolaevCudaCheck(cudaSetDevice(backend->id),"select snapshot device");
  std::vector<NikolaevDevice::State> packed(states.size());
  NikolaevCudaCheck(cudaMemcpy(packed.data(),backend->states,packed.size()*sizeof(packed[0]),cudaMemcpyDeviceToHost),"read walks and cycle histories");
  for(size_t i=0;i<states.size();i++) UnpackNikolaevState(packed[i],states[i]);
}

bool GPUNikolaevWalk::Save(FILE *file) const {
  const_cast<GPUNikolaevWalk*>(this)->Synchronize();
  return NikolaevWalk::Save(file);
}
bool GPUNikolaevWalk::Load(FILE *file) {
  resident=false;
  return NikolaevWalk::Load(file);
}
bool GPUNikolaevWalk::Validate(bool includeHistory) const {
  const_cast<GPUNikolaevWalk*>(this)->Synchronize();
  return NikolaevWalk::Validate(includeHistory);
}
#pragma pop_macro("Load")
