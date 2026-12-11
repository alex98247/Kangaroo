#ifndef NIKOLAEV_WALK_H
#define NIKOLAEV_WALK_H

#include "Nikolaev.h"
#include <array>
#include <cstdio>

// The jump function and the DP predicate use different hashes. Both depend
// only on the point, never on its herd, coefficient, age or worker number.
uint64_t NikolaevMix(uint64_t value);
bool NikolaevDP(uint64_t low,uint64_t high,unsigned bits);
// Distances are normalized so x(P)=x(Q+dG). Reject repeats and verify Q.
bool NikolaevWildCollision(Secp256K1 *secp,Point target,Int first,Int second,Int &candidate);

struct NikolaevWalkConfig {
  Secp256K1 *secp;
  NikolaevDomain domain;
  Point target;
  unsigned jumpBits;
  // Experimental controls; defaults preserve the original starts and jumps.
  Int tameMinimum;
  bool profileSeeds;
  std::array<Int,64> distance;
  std::array<Point,64> jump;

  NikolaevWalkConfig(Secp256K1 *secp,const NikolaevDomain &domain,Point target,unsigned bits);
  static unsigned Index(const Point &point);
};

struct NikolaevTrap {
  Point point;
  Int distance; // T: a; W: b*a, so x(P) = x(Q + (b*a)G), b in {-1,1}.
  uint32_t type;
};

class NikolaevWalk {
public:
  static const unsigned HISTORY=32;
  struct HistoryPoint {
    Point point;
    Int distance;
    int32_t sign;
    HistoryPoint();
  };
  struct State {
    Point point;
    Int distance; // P = aG + bQ, with canonical even y.
    int32_t sign;
    uint32_t type;
    uint64_t age;
    bool restart;
    unsigned historySize,historyNext;
    std::array<HistoryPoint,HISTORY> history;
    std::array<uint64_t,HISTORY> historyLow;
    State();
  };

  const NikolaevWalkConfig &config;
  std::vector<State> states;
  std::vector<NikolaevTrap> traps;
  uint64_t operations,dead,seeds,escapes;
  double seedSeconds;

  NikolaevWalk(const NikolaevWalkConfig &config,uint64_t seed,unsigned lanes=256);
  virtual ~NikolaevWalk() {}
  // One batched group addition per active walk, plus rare cycle escape additions.
  virtual void Step(unsigned dpBits);
  virtual bool Save(FILE *file) const;
  virtual bool Load(FILE *file);
  virtual bool Validate(bool includeHistory=false) const;
  virtual bool IsGPU() const { return false; }
  static void Canonical(State &state);
  static void BatchAdd(Secp256K1 *secp,std::vector<Point> &left,const std::vector<Point> &right);

protected:
  std::mt19937_64 random;
  Int SampleStart(uint32_t type);
  void Seed();
private:
  std::vector<Point> left,right;
  std::vector<unsigned> indices,selected;
  void Emit(const State &state);
  static int Repeated(const State &state);
  static void Remember(State &state);
  bool EscapeCycle(State &state,unsigned repeated);
};

#endif
