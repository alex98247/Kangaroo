#include "GPU/GPUEngine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

// Execute the actual device transfer helpers on the CPU. This checks their
// buffer layout and bounds; it does not emulate PTX arithmetic or GPU execution.
#define __device__ static
#define __syncthreads() ((void)0)
static struct { unsigned x; } threadIdx,blockDim;
#include "GPU/GPUDistance.h"

static void Require(bool ok,const char *message) {
  if(!ok) {
    fprintf(stderr,"GPU layout test failed: %s\n",message);
    exit(1);
  }
}

int main() {
  blockDim.x = 3;
  const uint64_t sentinel = UINT64_C(0xfeedabcdef123456);
  std::vector<uint64_t> buffer(GPU_GRP_SIZE*KSIZE*blockDim.x + 2,sentinel);
  for(unsigned t = 0; t < blockDim.x; t++) {
    threadIdx.x = t;
    uint64_t px[GPU_GRP_SIZE][4],py[GPU_GRP_SIZE][4];
    uint64_t distances[GPU_GRP_SIZE][DIST_WORDS];
#ifdef USE_SYMMETRY
    uint64_t jumps[GPU_GRP_SIZE];
#endif
    for(int g = 0; g < GPU_GRP_SIZE; g++) {
      for(int w = 0; w < 4; w++) {
        px[g][w] = UINT64_C(0x1000000000000000) + 10000*g + 100*t + w;
        py[g][w] = UINT64_C(0x2000000000000000) + 10000*g + 100*t + w;
      }
      for(int w = 0; w < DIST_WORDS; w++)
        distances[g][w] = UINT64_C(0x3000000000000000) + 10000*g + 100*t + w;
#ifdef USE_SYMMETRY
      jumps[g] = g + t;
#endif
    }
#ifdef USE_SYMMETRY
    StoreKangaroos(buffer.data()+1,px,py,distances,jumps);
#else
    StoreKangaroos(buffer.data()+1,px,py,distances);
#endif
    memset(px,0,sizeof(px));
    memset(py,0,sizeof(py));
    memset(distances,0,sizeof(distances));
#ifdef USE_SYMMETRY
    memset(jumps,0xff,sizeof(jumps));
    LoadKangaroos(buffer.data()+1,px,py,distances,jumps);
#else
    LoadKangaroos(buffer.data()+1,px,py,distances);
#endif
    for(int g = 0; g < GPU_GRP_SIZE; g++) {
      for(int w = 0; w < 4; w++) {
        Require(px[g][w] == UINT64_C(0x1000000000000000) + 10000*g + 100*t + w,"X transfer");
        Require(py[g][w] == UINT64_C(0x2000000000000000) + 10000*g + 100*t + w,"Y transfer");
      }
      for(int w = 0; w < DIST_WORDS; w++)
        Require(distances[g][w] == UINT64_C(0x3000000000000000) + 10000*g + 100*t + w,"distance transfer");
#ifdef USE_SYMMETRY
      Require(jumps[g] == g + t,"last-jump transfer");
#endif
    }
  }
  Require(buffer.front() == sentinel && buffer.back() == sentinel,"device buffer bounds");

  std::vector<uint32_t> output(2*ITEM_SIZE32 + 3,0xdeadbeef);
  uint32_t *out = output.data()+1;
  for(uint32_t pos = 0; pos < 2; pos++) {
    uint64_t x[4] = {1,2,3,4};
    uint64_t d[DIST_WORDS];
    for(int w = 0; w < DIST_WORDS; w++) d[w] = UINT64_MAX-w;
    uint64_t index = UINT64_C(0x123456789abcdef0) + pos;
    OutputDP(x,d,&index);
    uint32_t *record = out + 1 + pos*ITEM_SIZE32;
    Require(memcmp(record,x,sizeof(x)) == 0,"DP position output");
    Require(memcmp(record+8,d,sizeof(d)) == 0,"DP high distance output");
    uint64_t decodedIndex;
    memcpy(&decodedIndex,record+8+2*DIST_WORDS,8);
    Require(decodedIndex == index,"DP index offset");
  }
  Require(output.front() == 0xdeadbeef && output.back() == 0xdeadbeef,"DP buffer bounds");
  printf("GPU buffer layout OK (%d-bit distances)\n",64*DIST_WORDS);
  return 0;
}
