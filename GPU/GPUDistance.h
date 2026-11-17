/*
* This file is part of the BTCCollider distribution (https://github.com/JeanLucPons/Kangaroo).
* Copyright (c) 2020 Jean Luc PONS.
*
* This program is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, version 3.
*
* This program is distributed in the hope that it will be useful, but
* WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
* General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with this program. If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef GPUDISTANCEH
#define GPUDISTANCEH

#include "GPUEngine.h"

#ifndef IDX
#define IDX threadIdx.x
#endif

#if DIST_WORDS == 4
#define DP_EXTRA_DIST_WORDS(d) \
out[pos*ITEM_SIZE32 + 13] = ((uint32_t *)d)[4]; \
out[pos*ITEM_SIZE32 + 14] = ((uint32_t *)d)[5]; \
out[pos*ITEM_SIZE32 + 15] = ((uint32_t *)d)[6]; \
out[pos*ITEM_SIZE32 + 16] = ((uint32_t *)d)[7];
#else
#define DP_EXTRA_DIST_WORDS(d)
#endif

#define OutputDP(x,d,idx) {\
out[pos*ITEM_SIZE32 + 1] = ((uint32_t *)x)[0]; \
out[pos*ITEM_SIZE32 + 2] = ((uint32_t *)x)[1]; \
out[pos*ITEM_SIZE32 + 3] = ((uint32_t *)x)[2]; \
out[pos*ITEM_SIZE32 + 4] = ((uint32_t *)x)[3]; \
out[pos*ITEM_SIZE32 + 5] = ((uint32_t *)x)[4]; \
out[pos*ITEM_SIZE32 + 6] = ((uint32_t *)x)[5]; \
out[pos*ITEM_SIZE32 + 7] = ((uint32_t *)x)[6]; \
out[pos*ITEM_SIZE32 + 8] = ((uint32_t *)x)[7]; \
out[pos*ITEM_SIZE32 + 9] = ((uint32_t *)d)[0]; \
out[pos*ITEM_SIZE32 + 10] = ((uint32_t *)d)[1]; \
out[pos*ITEM_SIZE32 + 11] = ((uint32_t *)d)[2]; \
out[pos*ITEM_SIZE32 + 12] = ((uint32_t *)d)[3]; \
DP_EXTRA_DIST_WORDS(d) \
out[pos*ITEM_SIZE32 + 2*DIST_WORDS + 9] = ((uint32_t *)idx)[0]; \
out[pos*ITEM_SIZE32 + 2*DIST_WORDS + 10] = ((uint32_t *)idx)[1]; \
}

// ---------------------------------------------------------------------------------------

#ifdef USE_SYMMETRY
__device__ void LoadKangaroos(uint64_t *a,uint64_t px[GPU_GRP_SIZE][4],uint64_t py[GPU_GRP_SIZE][4],uint64_t dist[GPU_GRP_SIZE][DIST_WORDS],uint64_t *jumps) {
#else
__device__ void LoadKangaroos(uint64_t * a,uint64_t px[GPU_GRP_SIZE][4],uint64_t py[GPU_GRP_SIZE][4],uint64_t dist[GPU_GRP_SIZE][DIST_WORDS]) {
#endif

  __syncthreads();

  for(int g = 0; g<GPU_GRP_SIZE; g++) {
    
    uint64_t *x64 = (uint64_t *)px[g];
    uint64_t *y64 = (uint64_t *)py[g];
    uint64_t *d64 = (uint64_t *)dist[g];
    uint32_t stride = g * KSIZE * blockDim.x;

    x64[0] = (a)[IDX + 0 * blockDim.x + stride];
    x64[1] = (a)[IDX + 1 * blockDim.x + stride];
    x64[2] = (a)[IDX + 2 * blockDim.x + stride];
    x64[3] = (a)[IDX + 3 * blockDim.x + stride];

    y64[0] = (a)[IDX + 4 * blockDim.x + stride];
    y64[1] = (a)[IDX + 5 * blockDim.x + stride];
    y64[2] = (a)[IDX + 6 * blockDim.x + stride];
    y64[3] = (a)[IDX + 7 * blockDim.x + stride];

    d64[0] = (a)[IDX + 8 * blockDim.x + stride];
    d64[1] = (a)[IDX + 9 * blockDim.x + stride];
#if DIST_WORDS == 4
    d64[2] = (a)[IDX + 10 * blockDim.x + stride];
    d64[3] = (a)[IDX + 11 * blockDim.x + stride];
#endif

#ifdef USE_SYMMETRY
    jumps[g] = (a)[IDX + (8 + DIST_WORDS) * blockDim.x + stride];
#endif
  }

}

__device__ void LoadDists(uint64_t* a,uint64_t dist[GPU_GRP_SIZE][DIST_WORDS]) {

  __syncthreads();

  for(int g = 0; g < GPU_GRP_SIZE; g++) {

    uint64_t* d64 = (uint64_t*)dist[g];
    uint32_t stride = g * KSIZE * blockDim.x;

    d64[0] = (a)[IDX + 8 * blockDim.x + stride];
    d64[1] = (a)[IDX + 9 * blockDim.x + stride];
#if DIST_WORDS == 4
    d64[2] = (a)[IDX + 10 * blockDim.x + stride];
    d64[3] = (a)[IDX + 11 * blockDim.x + stride];
#endif

  }

}

__device__ void LoadKangaroo(uint64_t* a,uint32_t stride,uint64_t px[4],uint64_t py[4]) {

  uint64_t* x64 = (uint64_t*)px;
  uint64_t* y64 = (uint64_t*)py;

  x64[0] = (a)[IDX + 0 * blockDim.x + stride];
  x64[1] = (a)[IDX + 1 * blockDim.x + stride];
  x64[2] = (a)[IDX + 2 * blockDim.x + stride];
  x64[3] = (a)[IDX + 3 * blockDim.x + stride];

  y64[0] = (a)[IDX + 4 * blockDim.x + stride];
  y64[1] = (a)[IDX + 5 * blockDim.x + stride];
  y64[2] = (a)[IDX + 6 * blockDim.x + stride];
  y64[3] = (a)[IDX + 7 * blockDim.x + stride];

}

__device__ void LoadKangaroo(uint64_t* a,uint32_t stride,uint64_t px[4]) {

  uint64_t* x64 = (uint64_t*)px;

  x64[0] = (a)[IDX + 0 * blockDim.x + stride];
  x64[1] = (a)[IDX + 1 * blockDim.x + stride];
  x64[2] = (a)[IDX + 2 * blockDim.x + stride];
  x64[3] = (a)[IDX + 3 * blockDim.x + stride];

}

// ---------------------------------------------------------------------------------------

#ifdef USE_SYMMETRY
__device__ void StoreKangaroos(uint64_t *a,uint64_t px[GPU_GRP_SIZE][4],uint64_t py[GPU_GRP_SIZE][4],uint64_t dist[GPU_GRP_SIZE][DIST_WORDS],uint64_t *jumps) {
#else
__device__ void StoreKangaroos(uint64_t * a,uint64_t px[GPU_GRP_SIZE][4],uint64_t py[GPU_GRP_SIZE][4],uint64_t dist[GPU_GRP_SIZE][DIST_WORDS]) {
#endif

  __syncthreads();

  for(int g = 0; g < GPU_GRP_SIZE; g++) {
    uint64_t *x64 = (uint64_t *)px[g];
    uint64_t *y64 = (uint64_t *)py[g];
    uint64_t *d64 = (uint64_t *)dist[g];
    uint32_t stride = g * KSIZE * blockDim.x;

    (a)[IDX + 0 * blockDim.x + stride] = x64[0];
    (a)[IDX + 1 * blockDim.x + stride] = x64[1];
    (a)[IDX + 2 * blockDim.x + stride] = x64[2];
    (a)[IDX + 3 * blockDim.x + stride] = x64[3];

    (a)[IDX + 4 * blockDim.x + stride] = y64[0];
    (a)[IDX + 5 * blockDim.x + stride] = y64[1];
    (a)[IDX + 6 * blockDim.x + stride] = y64[2];
    (a)[IDX + 7 * blockDim.x + stride] = y64[3];

    (a)[IDX + 8 * blockDim.x + stride] = d64[0];
    (a)[IDX + 9 * blockDim.x + stride] = d64[1];
#if DIST_WORDS == 4
    (a)[IDX + 10 * blockDim.x + stride] = d64[2];
    (a)[IDX + 11 * blockDim.x + stride] = d64[3];
#endif

#ifdef USE_SYMMETRY
    (a)[IDX + (8 + DIST_WORDS) * blockDim.x + stride] = jumps[g];
#endif
  }

}

__device__ void StoreKangaroo(uint64_t* a,uint32_t stride,uint64_t px[4],uint64_t py[4]) {

  uint64_t* x64 = (uint64_t*)px;
  uint64_t* y64 = (uint64_t*)py;

  (a)[IDX + 0 * blockDim.x + stride] = x64[0];
  (a)[IDX + 1 * blockDim.x + stride] = x64[1];
  (a)[IDX + 2 * blockDim.x + stride] = x64[2];
  (a)[IDX + 3 * blockDim.x + stride] = x64[3];

  (a)[IDX + 4 * blockDim.x + stride] = y64[0];
  (a)[IDX + 5 * blockDim.x + stride] = y64[1];
  (a)[IDX + 6 * blockDim.x + stride] = y64[2];
  (a)[IDX + 7 * blockDim.x + stride] = y64[3];

}

__device__ void StoreDists(uint64_t* a,uint64_t dist[GPU_GRP_SIZE][DIST_WORDS]) {

  __syncthreads();

  for(int g = 0; g < GPU_GRP_SIZE; g++) {
    uint64_t* d64 = (uint64_t*)dist[g];
    uint32_t stride = g * KSIZE * blockDim.x;

    (a)[IDX + 8 * blockDim.x + stride] = d64[0];
    (a)[IDX + 9 * blockDim.x + stride] = d64[1];
#if DIST_WORDS == 4
    (a)[IDX + 10 * blockDim.x + stride] = d64[2];
    (a)[IDX + 11 * blockDim.x + stride] = d64[3];
#endif

  }

}

// ---------------------------------------------------------------------------------------

#endif // GPUDISTANCEH
