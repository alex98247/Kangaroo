#ifndef GPUNIKOLAEVH
#define GPUNIKOLAEVH

#include "../SECPK1/SECP256k1.h"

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
