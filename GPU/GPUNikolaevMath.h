#ifndef GPUNIKOLAEVMATHH
#define GPUNIKOLAEVMATHH

#include <stdint.h>

#ifdef __CUDACC__
#define NIK_INLINE __device__ __forceinline__
#else
#define NIK_INLINE inline
#endif

// Shared CUDA/host-test formulas. F supplies arithmetic modulo secp256k1's p.
namespace NikolaevMath {
NIK_INLINE void Copy(uint64_t *out,const uint64_t *in) {
  for(int i=0;i<4;i++) out[i]=in[i];
}
NIK_INLINE bool Zero(const uint64_t *a) { return !(a[0]|a[1]|a[2]|a[3]); }
NIK_INLINE void Clear(uint64_t *a) { for(int i=0;i<4;i++) a[i]=0; }
template<class F> NIK_INLINE void Add(uint64_t *r,uint64_t *a,uint64_t *b) {
  uint64_t negative[4];
  F::Negate(negative,b);
  F::Sub(r,a,negative);
}
template<class F> NIK_INLINE void Double(uint64_t *x,uint64_t *y,uint64_t *z) {
  if(Zero(z) || Zero(y)) { Clear(x); Clear(y); Clear(z); return; }
  uint64_t a[4],b[4],c[4],d[4],e[4],f[4],t[4],nx[4],ny[4],nz[4];
  F::Sqr(a,x); F::Sqr(b,y); F::Sqr(c,b);
  Add<F>(t,x,b); F::Sqr(d,t); F::Sub(d,d,a); F::Sub(d,d,c); Add<F>(d,d,d);
  Add<F>(e,a,a); Add<F>(e,e,a); F::Sqr(f,e);
  Add<F>(t,d,d); F::Sub(nx,f,t);
  F::Sub(t,d,nx); F::Mul(ny,e,t);
  Add<F>(c,c,c); Add<F>(c,c,c); Add<F>(c,c,c); F::Sub(ny,ny,c);
  F::Mul(nz,y,z); Add<F>(nz,nz,nz);
  Copy(x,nx); Copy(y,ny); Copy(z,nz);
}
template<class F> NIK_INLINE void AddMixed(uint64_t *x,uint64_t *y,uint64_t *z,
                                           uint64_t *ax,uint64_t *ay) {
  if(Zero(z)) { Copy(x,ax); Copy(y,ay); Clear(z); z[0]=1; return; }
  uint64_t zz[4],u[4],s[4],h[4],r[4],hh[4],hhh[4],v[4],t[4],nx[4],ny[4],nz[4];
  F::Sqr(zz,z); F::Mul(u,ax,zz); F::Mul(t,z,zz); F::Mul(s,ay,t);
  F::Sub(h,u,x); F::Sub(r,s,y);
  if(Zero(h)) {
    if(Zero(r)) Double<F>(x,y,z);
    else { Clear(x); Clear(y); Clear(z); }
    return;
  }
  F::Sqr(hh,h); F::Mul(hhh,h,hh); F::Mul(v,x,hh);
  F::Sqr(nx,r); F::Sub(nx,nx,hhh); Add<F>(t,v,v); F::Sub(nx,nx,t);
  F::Sub(t,v,nx); F::Mul(ny,r,t); F::Mul(t,y,hhh); F::Sub(ny,ny,t);
  F::Mul(nz,z,h);
  Copy(x,nx); Copy(y,ny); Copy(z,nz);
}
template<class F> NIK_INLINE void Multiply(uint64_t *scalar,uint64_t *table,
                                           uint64_t *x,uint64_t *y,uint64_t *z) {
  Clear(x); Clear(y); Clear(z);
  for(int nibble=0;nibble<64;nibble++) {
    unsigned digit = (unsigned)((scalar[nibble/16] >> (4*(nibble%16))) & 15);
    if(digit) {
      uint64_t *point = table + (nibble*16+digit)*8;
      AddMixed<F>(x,y,z,point,point+4);
    }
  }
}
}

#undef NIK_INLINE
#endif
