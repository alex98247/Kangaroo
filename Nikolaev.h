#ifndef NIKOLAEVH
#define NIKOLAEVH

#include "SECPK1/SECP256k1.h"
#include <cmath>
#include <random>
#include <stdexcept>

// Tame and wild sampling sets from Nikolaev (2015), pp. 100-101.
// Walks start in these sets; their shared point map is in NikolaevWalk.cpp.
struct NikolaevDomain {
  Int half,center,radius,wildSize;
  double tau;

  NikolaevDomain(Int start,Int end,double requestedTau) {
    if(!std::isfinite(requestedTau) || requestedTau <= 0 || requestedTau > 2)
      throw std::invalid_argument("Nikolaev tau must be finite and in (0,2]");
    uint64_t numerator = (uint64_t)std::llround(requestedTau * 4294967296.0);
    if(numerator == 0)
      throw std::invalid_argument("Nikolaev tau is below the supported precision (2^-32)");
    tau = (double)numerator / 4294967296.0;
    Int width(end);
    width.Sub(&start);
    if(width.IsNegative() || width.IsZero())
      throw std::invalid_argument("Nikolaev range start must be below end");
    // The paper assumes even N. Round the width up to the next even integer.
    half.Set(&width);
    half.AddOne();
    half.ShiftR(1);
    center.Set(&start);
    center.Add(&half);
    radius.Set(&half);
    radius.Mult(numerator);
    radius.ShiftR(33); // floor(tau*N/4), with N = 2*half
    if(radius.IsZero())
      throw std::invalid_argument("Nikolaev wild interval is empty at this tau; enlarge the interval or tau");
    wildSize.Set(&radius);
    wildSize.Add(&radius);
  }

  static Int Uniform(Int maximum,std::mt19937_64 &random) {
    Int result((uint64_t)0);
    int bits = maximum.GetBitLength();
    int words = (bits+63)/64;
    do {
      for(int i=0;i<words;i++) result.bits64[i] = random();
      if(bits%64) result.bits64[words-1] &= (UINT64_C(1) << (bits%64))-1;
    } while(result.IsGreater(&maximum));
    return result;
  }

  Int Sample(bool wild,std::mt19937_64 &random,Int order) const {
    if(!wild) return Uniform(half,random);
    Int result = Uniform(wildSize,random);
    Int offset(radius);
    result.Sub(&offset);
    if(result.IsNegative()) result.Add(&order);
    return result;
  }

  double ModelSamples() {
    const double pi = 3.14159265358979323846;
    return (1+(std::sqrt(2.0)-1)*tau/2)*std::sqrt(pi*half.ToDouble());
  }
};

// Handle infinity and opposite points explicitly; AddDirect assumes generic inputs.
inline Point NikolaevAdd(Secp256K1 *secp,Point left,Point right) {
  if(left.isZero()) return right;
  if(right.isZero()) return left;
  if(left.x.IsEqual(&right.x)) {
    if(left.y.IsEqual(&right.y)) return secp->DoubleDirect(left);
    Point zero;
    zero.Clear();
    return zero;
  }
  return secp->AddDirect(left,right);
}

inline std::vector<Point> NikolaevPublicKeys(Secp256K1 *secp,std::vector<Int> scalars) {
  // ComputePublicKeys' batch inversion cannot accept an infinity z coordinate.
  std::vector<bool> zero(scalars.size());
  for(size_t i=0;i<scalars.size();i++) {
    zero[i] = scalars[i].IsZero();
    if(zero[i]) scalars[i].SetInt32(1);
  }
  std::vector<Point> points = secp->ComputePublicKeys(scalars);
  for(size_t i=0;i<points.size();i++) if(zero[i]) points[i].Clear();
  return points;
}

#endif
