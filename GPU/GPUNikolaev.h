#ifndef GPUNIKOLAEVH
#define GPUNIKOLAEVH

#include "../SECPK1/SECP256k1.h"
#include "../NikolaevWalk.h"

// Persistent CUDA walks. Only new seed coefficients and bounded DP results
// cross PCIe during search; full cycle histories are read for checkpoints/checks.
class GPUNikolaevWalk : public NikolaevWalk {
public:
  GPUNikolaevWalk(const NikolaevWalkConfig &config,uint64_t seed,int device,
                 unsigned lanes=4096,unsigned batchSteps=64);
  ~GPUNikolaevWalk() override;
  void Step(unsigned dpBits) override;
  bool Save(FILE *file) const override;
  bool Load(FILE *file) override;
  bool Validate(bool includeHistory=false) const override;
  bool IsGPU() const override { return true; }
  void Synchronize();
private:
  struct Device;
  Device *backend;
  unsigned batchSteps;
  bool resident;
  GPUNikolaevWalk(const GPUNikolaevWalk&)=delete;
  GPUNikolaevWalk &operator=(const GPUNikolaevWalk&)=delete;
};

// Separate sampler backend: it does not reuse the classic kangaroo walk kernel.
class GPUNikolaev {
public:
  GPUNikolaev(Secp256K1 *secp,int device);
  ~GPUNikolaev();
  std::vector<Point> Generate(const std::vector<Int> &scalars);
private:
  GPUNikolaev(const GPUNikolaev&) = delete;
  GPUNikolaev &operator=(const GPUNikolaev&) = delete;
  int device;
  uint64_t *table;
  uint64_t *input;
  uint64_t *output;
  size_t capacity;
};

inline std::vector<uint64_t> NikolaevGeneratorTable(Secp256K1 *secp) {
  std::vector<uint64_t> result(64*16*8,0);
  Point base(secp->G);
  for(int nibble=0;nibble<64;nibble++) {
    Point point(base);
    for(int digit=1;digit<16;digit++) {
      size_t pos = (nibble*16+digit)*8;
      for(int i=0;i<4;i++) {
        result[pos+i] = point.x.bits64[i];
        result[pos+4+i] = point.y.bits64[i];
      }
      if(digit==1) point=secp->DoubleDirect(base);
      else if(digit<15) point=secp->AddDirect(point,base);
    }
    for(int bit=0;bit<4;bit++) base=secp->DoubleDirect(base);
  }
  return result;
}

#endif
