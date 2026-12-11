#include "NikolaevWalk.h"
#include "SECPK1/IntGroup.h"
#include <algorithm>
#include <cstring>
#include <locale>
#include <sstream>
#include <chrono>

const unsigned NikolaevWalk::HISTORY;

bool NikolaevWildCollision(Secp256K1 *secp,Point target,Int first,Int second,Int &candidate) {
  if(first.IsEqual(&second)) return false;
  Int inverseTwo(secp->order); inverseTwo.AddOne(); inverseTwo.ShiftR(1);
  candidate=first; candidate.ModAddK1order(&second); candidate.ModNegK1order();
  candidate.ModMulK1order(&inverseTwo);
  return secp->ComputePublicKey(&candidate).equals(target);
}

uint64_t NikolaevMix(uint64_t value) {
  value^=value>>30; value*=UINT64_C(0xbf58476d1ce4e5b9);
  value^=value>>27; value*=UINT64_C(0x94d049bb133111eb);
  return value^(value>>31);
}

bool NikolaevDP(uint64_t low,uint64_t high,unsigned bits) {
  uint64_t hash=NikolaevMix(low^NikolaevMix(high^UINT64_C(0xd1b54a32d192ed03)));
  return bits==0 || (hash & ((UINT64_C(1)<<bits)-1))==0;
}

unsigned NikolaevWalkConfig::Index(const Point &point) {
  return NikolaevMix(point.x.bits64[0]^point.x.bits64[2]^UINT64_C(0x9e3779b97f4a7c15))&31;
}

NikolaevWalkConfig::NikolaevWalkConfig(Secp256K1 *curve,const NikolaevDomain &sets,Point key,unsigned bits)
  : secp(curve),domain(sets),target(key),jumpBits(bits) {
  tameMinimum.SetInt32(0); profileSeeds=false;
  if(bits>59) throw std::invalid_argument("Nikolaev DP bits must be between 0 and 59");
  // A short walk wanders about radius/32 before reaching a DP. The jump
  // table remains fixed when the storage threshold is raised later.
  Int scale(domain.radius);
  if(domain.half.IsLower(&scale)) scale.Set(&domain.half);
  scale.ShiftR(5+(bits+1)/2);
  if(scale.IsZero()) scale.SetInt32(1);
  std::mt19937_64 generator(UINT64_C(0x4e696b6f6c616576));
  std::vector<Int> scalars;
  for(unsigned i=0;i<distance.size();i++) {
    Int value=NikolaevDomain::Uniform(scale,generator);
    value.AddOne();
    // A separate table provides deterministic exits from longer cycles.
    if(i>=32) { value.Add(&scale); value.Add(&scale); value.Add(i); }
    for(unsigned previous=0;previous<i;previous++)
      if(value.IsEqual(&distance[previous])) { value.AddOne(); previous=(unsigned)-1; }
    distance[i]=value;
    scalars.push_back(value);
  }
  std::vector<Point> points=NikolaevPublicKeys(secp,scalars);
  std::copy(points.begin(),points.end(),jump.begin());
}

NikolaevWalk::HistoryPoint::HistoryPoint() : sign(0) {
  point.Clear(); distance.SetInt32(0);
}

NikolaevWalk::State::State() : sign(0),type(0),age(0),restart(true),historySize(0),historyNext(0) {
  point.Clear(); distance.SetInt32(0);
}

NikolaevWalk::NikolaevWalk(const NikolaevWalkConfig &settings,uint64_t seed,unsigned lanes)
  : config(settings),states(lanes),operations(0),dead(0),seeds(0),escapes(0),seedSeconds(0),random(seed) {
  if(lanes==0 || lanes>4096) throw std::invalid_argument("Invalid Nikolaev walk batch size");
  for(unsigned i=0;i<lanes;i++) {
    states[i].type=i&1; states[i].sign=(i&1)?1:0;
    if(states[i].type) { states[i].point=config.target; Canonical(states[i]); }
  }
  left.reserve(lanes); right.reserve(lanes); indices.reserve(lanes); selected.resize(lanes);
  traps.reserve(lanes*2);
}

void NikolaevWalk::Canonical(State &state) {
  if(!state.point.isZero() && (state.point.y.bits64[0]&1)) {
    state.point.y.ModNeg();
    if(!state.distance.IsZero()) state.distance.ModNegK1order();
    state.sign=-state.sign;
  }
}

void NikolaevWalk::BatchAdd(Secp256K1 *secp,std::vector<Point> &a,const std::vector<Point> &b) {
  if(a.empty()) return;
  std::vector<Int> inverse(a.size());
  for(size_t i=0;i<a.size();i++) {
    Point &other=const_cast<Point&>(b[i]);
    inverse[i].ModSub(&other.x,&a[i].x);
    // One zero denominator would poison the complete inversion batch.
    if(inverse[i].IsZero() || a[i].isZero() || other.isZero()) inverse[i].SetInt32(1);
  }
  IntGroup group((int)a.size());
  group.Set(inverse.data()); group.ModInv();
  for(size_t i=0;i<a.size();i++) {
    if(a[i].isZero() || const_cast<Point&>(b[i]).isZero() || a[i].x.IsEqual((Int*)&b[i].x)) {
      a[i]=NikolaevAdd(secp,a[i],b[i]);
      continue;
    }
    Int slope; slope.ModSub((Int*)&b[i].y,&a[i].y); slope.ModMulK1(&inverse[i]);
    Int x; x.ModSquareK1(&slope); x.ModSub(&a[i].x); x.ModSub((Int*)&b[i].x);
    Int y; y.ModSub(&a[i].x,&x); y.ModMulK1(&slope); y.ModSub(&a[i].y);
    a[i].x=x; a[i].y=y; a[i].z.SetInt32(1);
  }
}

int NikolaevWalk::Repeated(const State &state) {
  for(unsigned i=0;i<state.historySize;i++)
    if(state.historyLow[i]==state.point.x.bits64[0] &&
       state.history[i].point.x.bits64[1]==state.point.x.bits64[1]) return (int)i;
  return -1;
}

void NikolaevWalk::Remember(State &state) {
  state.historyLow[state.historyNext]=state.point.x.bits64[0];
  HistoryPoint &item=state.history[state.historyNext];
  item.point=state.point; item.distance=state.distance; item.sign=state.sign;
  state.historyNext=(state.historyNext+1)%HISTORY;
  state.historySize=(std::min)(state.historySize+1,HISTORY);
}

bool NikolaevWalk::EscapeCycle(State &state,unsigned repeated) {
  unsigned length=(state.historyNext+HISTORY-repeated)%HISTORY;
  if(length==0) length=HISTORY;
  unsigned minimum=repeated;
  uint64_t hash=0;
  for(unsigned i=0;i<length;i++) {
    unsigned index=(repeated+i)%HISTORY;
    HistoryPoint &item=state.history[index];
    hash^=NikolaevMix(item.point.x.bits64[0]^NikolaevMix(item.point.x.bits64[1]));
    if(item.point.x.IsLower(&state.history[minimum].point.x)) minimum=index;
  }
  // The same cycle, entered at any vertex or by either herd, has the same
  // minimum and rotation-independent hash. Reject exits still in this cycle;
  // this also prevents reusing an earlier escape edge when it closes a loop.
  HistoryPoint base=state.history[minimum];
  unsigned first=32+(NikolaevMix(hash^length)&31);
  for(unsigned trial=0;trial<32;trial++) {
    unsigned jump=32+((first-32+trial)&31);
    Point point=NikolaevAdd(config.secp,base.point,config.jump[jump]);
    Int coefficient(base.distance); coefficient.ModAddK1order((Int*)&config.distance[jump]);
    int32_t sign=base.sign;
    if(!point.isZero() && (point.y.bits64[0]&1)) {
      point.y.ModNeg(); if(!coefficient.IsZero()) coefficient.ModNegK1order(); sign=-sign;
    }
    operations++;
    bool inside=false;
    for(unsigned i=0;i<length;i++) {
      const Point &other=state.history[(repeated+i)%HISTORY].point;
      if(point.x.bits64[0]==other.x.bits64[0] && point.x.bits64[1]==other.x.bits64[1]) { inside=true; break; }
    }
    if(inside) continue;
    state.point=point; state.distance=coefficient; state.sign=sign;
    state.historyLow[0]=base.point.x.bits64[0];
    state.history[0]=base; state.historySize=1; state.historyNext=1;
    Remember(state); escapes++;
    return true;
  }
  return false;
}

Int NikolaevWalk::SampleStart(uint32_t type) {
  Int minimum(config.tameMinimum);
  if(type || minimum.IsZero()) return config.domain.Sample(type!=0,random,config.secp->order);
  Int width(config.domain.half); width.Sub(&minimum);
  Int distance=NikolaevDomain::Uniform(width,random); distance.Add(&minimum);
  return distance;
}

void NikolaevWalk::Seed() {
  std::chrono::steady_clock::time_point seedStart;
  if(config.profileSeeds) seedStart=std::chrono::steady_clock::now();
  indices.clear();
  std::vector<Int> scalars;
  for(unsigned i=0;i<states.size();i++) if(states[i].restart) {
    State &state=states[i];
    state.distance=SampleStart(state.type);
    state.sign=state.type?1:0;
    state.age=0; state.restart=false; state.historySize=state.historyNext=0;
    Int scalar(state.distance);
    if(scalar.bits64[3]>>63) scalar.ModNegK1order();
    scalars.push_back(scalar); indices.push_back(i);
  }
  if(indices.empty()) return;
  left=NikolaevPublicKeys(config.secp,scalars);
  right.clear();
  for(size_t i=0;i<indices.size();i++) {
    State &state=states[indices[i]];
    if(!left[i].isZero() && (state.distance.bits64[3]>>63)) left[i].y.ModNeg();
    Point extra; extra.Clear();
    if(state.type) extra=config.target;
    right.push_back(extra);
  }
  BatchAdd(config.secp,left,right);
  for(size_t i=0;i<indices.size();i++) {
    State &state=states[indices[i]];
    state.point=left[i]; Canonical(state); Remember(state);
    // A wild infinity directly reveals the key. Do not lose it on the first step.
    if(state.type && state.point.isZero()) Emit(state);
  }
  seeds+=indices.size();
  if(config.profileSeeds)
    seedSeconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-seedStart).count();
}

void NikolaevWalk::Emit(const State &state) {
  NikolaevTrap trap;
  trap.point=state.point; trap.distance=state.distance; trap.type=state.type;
  if(state.sign<0 && !trap.distance.IsZero()) trap.distance.ModNegK1order();
  traps.push_back(trap);
}

void NikolaevWalk::Step(unsigned dpBits) {
  if(dpBits>59) throw std::invalid_argument("Invalid Nikolaev DP bits");
  traps.clear(); Seed();
  left.clear(); right.clear();
  for(unsigned i=0;i<states.size();i++) {
    selected[i]=NikolaevWalkConfig::Index(states[i].point);
    left.push_back(states[i].point); right.push_back(config.jump[selected[i]]);
  }
  // Preserve the old points for deterministic two-cycle escape.
  std::vector<Point> previous(left);
  BatchAdd(config.secp,left,right);
  indices.clear(); right.clear();
  std::vector<Point> escapePoints;
  for(unsigned i=0;i<states.size();i++) {
    State &state=states[i];
    state.point=left[i]; state.distance.ModAddK1order((Int*)&config.distance[selected[i]]);
    bool flipped=!state.point.isZero() && (state.point.y.bits64[0]&1);
    Canonical(state);
    // If P -> -(P+J) selects J again, the ordinary map has a two-cycle.
    // Escape from its smaller x representative, whichever side we entered.
    // This rule depends only on P and preserves coalescence across herds.
    if(flipped && !previous[i].isZero() &&
       NikolaevWalkConfig::Index(state.point)==selected[i]) {
      if(previous[i].x.IsLower(&state.point.x)) {
        state.point=previous[i]; state.distance.ModNegK1order();
        state.distance.ModSubK1order((Int*)&config.distance[selected[i]]);
        state.sign=-state.sign;
      }
      escapePoints.push_back(state.point); right.push_back(config.jump[32]); indices.push_back(i);
    }
  }
  BatchAdd(config.secp,escapePoints,right);
  for(size_t i=0;i<indices.size();i++) {
    State &state=states[indices[i]];
    state.point=escapePoints[i]; state.distance.ModAddK1order((Int*)&config.distance[32]); Canonical(state);
  }
  operations+=states.size()+indices.size(); escapes+=indices.size();
  const uint64_t maxAge=UINT64_C(20)<<dpBits;
  for(State &state:states) {
    state.age++;
    if(state.point.isZero() || NikolaevDP(state.point.x.bits64[0],state.point.x.bits64[1],dpBits)) {
      Emit(state); state.restart=true;
    } else if(state.age>=maxAge) {
      dead++; state.restart=true;
    } else {
      int repeated=Repeated(state);
      if(repeated<0) Remember(state);
      else if(!EscapeCycle(state,(unsigned)repeated)) { dead++; state.restart=true; }
      else if(state.point.isZero() || NikolaevDP(state.point.x.bits64[0],state.point.x.bits64[1],dpBits)) {
        Emit(state); state.restart=true;
      }
    }
  }
}

namespace {
template<typename T> bool Write(FILE *file,const T &value) { return fwrite(&value,sizeof(value),1,file)==1; }
template<typename T> bool Read(FILE *file,T &value) { return fread(&value,sizeof(value),1,file)==1; }
bool WriteInt(FILE *file,const Int &value) { return fwrite(value.bits64,32,1,file)==1; }
bool ReadInt(FILE *file,Int &value) { value.SetInt32(0); return fread(value.bits64,32,1,file)==1; }
}

bool NikolaevWalk::Save(FILE *file) const {
  std::ostringstream stream; stream.imbue(std::locale::classic()); stream<<random;
  std::string rng=stream.str();
  uint32_t size=(uint32_t)states.size(),length=(uint32_t)rng.size();
  if(!Write(file,size) || !Write(file,length) || fwrite(rng.data(),length,1,file)!=1) return false;
  for(const State &state:states) {
    uint8_t restart=state.restart;
    if(!WriteInt(file,state.point.x) || !WriteInt(file,state.point.y) || !WriteInt(file,state.distance) ||
       !Write(file,state.sign) || !Write(file,state.type) || !Write(file,state.age) || !Write(file,restart) ||
       !Write(file,state.historySize) || !Write(file,state.historyNext)) return false;
    for(const HistoryPoint &item:state.history)
      if(!WriteInt(file,item.point.x) || !WriteInt(file,item.point.y) ||
         !WriteInt(file,item.distance) || !Write(file,item.sign)) return false;
  }
  return true;
}

bool NikolaevWalk::Load(FILE *file) {
  uint32_t size=0,length=0;
  if(!Read(file,size) || size==0 || size>4096 || !Read(file,length) || length>16384 || length==0) return false;
  std::string rng(length,'\0');
  if(fread(&rng[0],length,1,file)!=1) return false;
  std::istringstream stream(rng); stream.imbue(std::locale::classic());
  if(!(stream>>random)) return false;
  stream>>std::ws; if(!stream.eof()) return false;
  states.resize(size); selected.resize(size);
  for(State &state:states) {
    uint8_t restart=0;
    if(!ReadInt(file,state.point.x) || !ReadInt(file,state.point.y) || !ReadInt(file,state.distance) ||
       !Read(file,state.sign) || !Read(file,state.type) || !Read(file,state.age) || !Read(file,restart) ||
       !Read(file,state.historySize) || !Read(file,state.historyNext) || restart>1 ||
       state.type>1 || state.historySize>HISTORY || state.historyNext>=HISTORY ||
       (state.historySize<HISTORY && state.historyNext!=state.historySize) ||
       (state.type==0 ? state.sign!=0 : (state.sign!=1 && state.sign!=-1))) return false;
    state.restart=restart!=0;
    if(state.point.x.IsZero() && state.point.y.IsZero()) state.point.Clear();
    else state.point.z.SetInt32(1);
    for(HistoryPoint &item:state.history) {
      if(!ReadInt(file,item.point.x) || !ReadInt(file,item.point.y) ||
         !ReadInt(file,item.distance) || !Read(file,item.sign)) return false;
      if(item.point.x.IsZero() && item.point.y.IsZero()) item.point.Clear();
      else item.point.z.SetInt32(1);
    }
  }
  for(State &state:states) for(unsigned i=0;i<HISTORY;i++)
    state.historyLow[i]=state.history[i].point.x.bits64[0];
  return Validate(true);
}

bool NikolaevWalk::Validate(bool includeHistory) const {
  for(const State &state:states) {
    for(unsigned i=0;i<1+(includeHistory?state.historySize:0);i++) {
      Int coefficient=i?state.history[i-1].distance:state.distance;
      Point point=i?state.history[i-1].point:state.point;
      int32_t sign=i?state.history[i-1].sign:state.sign;
      if(coefficient.IsGreaterOrEqual(&config.secp->order) ||
         (state.type==0 ? sign!=0 : (sign!=1 && sign!=-1))) return false;
      Point expected=config.secp->ComputePublicKey(&coefficient);
      if(expected.isZero()) expected.Clear();
      if(state.type) {
        Point extra=config.target;
        if(sign<0 && !extra.isZero()) extra.y.ModNeg();
        expected=NikolaevAdd(config.secp,expected,extra);
      }
      if(!expected.equals(point) || (!point.isZero() && (point.y.bits64[0]&1))) return false;
    }
  }
  return true;
}
