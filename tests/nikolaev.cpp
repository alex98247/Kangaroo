#include "Nikolaev.h"
#include "NikolaevWalk.h"
#include "HashTable.h"
#include "GPU/GPUNikolaev.h"
#include "GPU/GPUNikolaevMath.h"
#include "GPU/GPUNikolaevState.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void Require(bool ok,const char *message) {
  if(!ok) { fprintf(stderr,"Nikolaev test failed: %s\n",message); exit(1); }
}

// Exercise the actual CUDA formulas on the CPU using Int field operations.
struct HostField {
  static void Inv(uint64_t *r,uint64_t *a) { Int x=Read(a); x.ModInv(); Write(r,x); }
  static Int Read(uint64_t *a) {
    Int value((uint64_t)0);
    for(int i=0;i<4;i++) value.bits64[i]=a[i];
    return value;
  }
  static void Write(uint64_t *out,Int value) {
    for(int i=0;i<4;i++) out[i]=value.bits64[i];
  }
  static void Mul(uint64_t *r,uint64_t *a,uint64_t *b) {
    Int x=Read(a),y=Read(b); x.ModMulK1(&y); Write(r,x);
  }
  static void Sqr(uint64_t *r,uint64_t *a) { Int x=Read(a); x.ModSquareK1(&x); Write(r,x); }
  static void Sub(uint64_t *r,uint64_t *a,uint64_t *b) {
    Int x=Read(a),y=Read(b); x.ModSub(&y); Write(r,x);
  }
  static void Negate(uint64_t *r,uint64_t *a) {
    Int x=Read(a); if(!x.IsZero()) x.ModNeg(); Write(r,x);
  }
};

static Point Affine(uint64_t *x,uint64_t *y,uint64_t *z) {
  Point result;
  result.Clear();
  if(NikolaevMath::Zero(z)) return result;
  Int inverse=HostField::Read(z); inverse.ModInv();
  Int square(inverse); square.ModSquareK1(&inverse);
  Int cube(square); cube.ModMulK1(&inverse);
  result.x=HostField::Read(x); result.x.ModMulK1(&square);
  result.y=HostField::Read(y); result.y.ModMulK1(&cube);
  result.z.SetInt32(1);
  return result;
}

static std::string Snapshot(NikolaevWalk &walk) {
  FILE *file=tmpfile(); Require(file!=NULL,"snapshot file");
  Require(walk.Save(file),"save walk state");
  long length=ftell(file); Require(length>0,"snapshot length");
  rewind(file);
  std::string result((size_t)length,'\0');
  Require(fread(&result[0],result.size(),1,file)==1,"read snapshot");
  fclose(file); return result;
}

struct PreparedWalk : NikolaevWalk {
  PreparedWalk(const NikolaevWalkConfig &c,uint64_t seed,unsigned lanes) : NikolaevWalk(c,seed,lanes) {}
  using NikolaevWalk::Seed;
};

static void DeviceWalkTests(Secp256K1 &secp) {
  Int start((uint64_t)0),end(UINT64_MAX),secret((uint64_t)65537);
  Point target=secp.ComputePublicKey(&secret);
  NikolaevDomain domain(start,end,0.25);
  NikolaevWalkConfig config(&secp,domain,target,5);
  auto packedConfig=PackNikolaevConfig(config);
  {
    NikolaevWalk::State zero; zero.point=secp.G; zero.point.y.ModNeg();
    zero.type=WILD; zero.sign=1; zero.distance.SetInt32(0);
    NikolaevWalk::Canonical(zero);
    Require(zero.distance.IsZero() && zero.sign==-1,"canonical negation keeps coefficient zero reduced");
  }
  std::vector<uint64_t> table=NikolaevGeneratorTable(&secp);
  // Boundary/carry cases for the scalar arithmetic used on the device.
  std::mt19937_64 random(91234);
  Int last(secp.order); last.SubOne();
  std::vector<Int> values={Int((uint64_t)0),Int((uint64_t)1),last};
  for(unsigned i=0;i<20;i++) values.push_back(NikolaevDomain::Uniform(last,random));
  for(Int a:values) for(Int b:values) {
    uint64_t result[4]; memcpy(result,a.bits64,32);
    Int expected(a); expected.ModAddK1order(&b);
    NikolaevDevice::AddScalar(result,b.bits64);
    Require(memcmp(result,expected.bits64,32)==0,"device scalar add modulo order");
    NikolaevDevice::NegScalar(result); if(!expected.IsZero()) expected.ModNegK1order();
    Require(memcmp(result,expected.bits64,32)==0,"device scalar negation modulo order");
  }
  // GPU start formulas, including a negative offset, zero scalar and infinity.
  Int negative(secret); negative.ModNegK1order();
  for(uint32_t type: {0U,1U}) for(Int value: {Int((uint64_t)0),Int((uint64_t)1),last,negative}) {
    NikolaevDevice::State state={}; state.type=type;
    NikolaevDevice::Seed seed={}; memcpy(seed.distance,value.bits64,32);
    NikolaevDevice::Result result={};
    NikolaevDevice::Start<HostField>(state,seed,packedConfig,table.data(),result);
    NikolaevWalk::State unpacked; UnpackNikolaevState(state,unpacked);
    PreparedWalk check(config,1,1); check.states[0]=unpacked;
    Require(check.Validate(true),"device start point/coefficient/history invariant");
    Require(result.seeds==1,"device start count");
    Require(result.count==(type && unpacked.point.isZero()?1U:0U),"seeded infinity trap");
    if(type && value.IsEqual(&negative)) {
      NikolaevDevice::Advance<HostField>(state,packedConfig,0,result);
      Require(result.count==2 && state.restart,"seed infinity plus subsequent DP fits output");
    }
  }
  PreparedWalk cpu(config,1234,32);
  uint64_t deviceEscapes=0; bool fullHistory=false;
  for(unsigned iteration=0;iteration<192;iteration++) {
    unsigned bits=iteration<128?5:6; // A raised DP threshold must keep the map.
    cpu.Seed();
    std::vector<NikolaevDevice::State> packed;
    for(auto &state:cpu.states) packed.push_back(PackNikolaevState(state));
    uint64_t oldOps=cpu.operations,oldDead=cpu.dead,oldEscapes=cpu.escapes;
    cpu.Step(bits);
    uint64_t ops=0,dead=0,escapes=0,traps=0;
    for(unsigned i=0;i<packed.size();i++) {
      NikolaevDevice::Result result={};
      NikolaevDevice::Advance<HostField>(packed[i],packedConfig,bits,result);
      NikolaevWalk::State state; UnpackNikolaevState(packed[i],state);
      fullHistory=fullHistory || state.historySize==NikolaevWalk::HISTORY;
      auto &expected=cpu.states[i];
      Require(state.point.equals(expected.point) && state.distance.IsEqual((Int*)&expected.distance) &&
        state.sign==expected.sign && state.type==expected.type && state.age==expected.age &&
        state.restart==expected.restart && state.historySize==expected.historySize &&
        state.historyNext==expected.historyNext,"device and CPU walk state differ");
      for(unsigned j=0;j<state.historySize;j++)
        Require(state.history[j].point.equals(expected.history[j].point) &&
          state.history[j].distance.IsEqual((Int*)&expected.history[j].distance) &&
          state.history[j].sign==expected.history[j].sign,"device and CPU cycle history differ");
      if(result.count) {
        NikolaevTrap trap=UnpackNikolaevTrap(result.traps[0]);
        Require(traps<cpu.traps.size() && trap.point.equals(cpu.traps[traps].point) &&
          trap.distance.IsEqual(&cpu.traps[traps].distance) && trap.type==cpu.traps[traps].type,
          "device trap normalization/order differs from CPU");
      }
      ops+=result.operations; dead+=result.dead; escapes+=result.escapes; traps+=result.count;
    }
    Require(ops==cpu.operations-oldOps && dead==cpu.dead-oldDead && escapes==cpu.escapes-oldEscapes &&
      traps==cpu.traps.size(),"device walk counters differ from CPU");
    deviceEscapes+=escapes;
  }
  Require(deviceEscapes>0,"device cycle escapes exercised");
  Require(fullHistory,"device history ring capacity exercised");
  PreparedWalk aged(config,1,1);
  aged.states[0].point=secp.G; aged.states[0].distance.SetInt32(1);
  aged.states[0].restart=false; aged.states[0].age=(UINT64_C(20)<<59)-1;
  auto agedState=PackNikolaevState(aged.states[0]);
  NikolaevDevice::Result result={};
  NikolaevDevice::Advance<HostField>(agedState,packedConfig,59,result); aged.Step(59);
  Require(result.dead==1 && agedState.restart && aged.dead==1 && aged.states[0].restart,
    "device and CPU age limit at DP59");
}

static void WalkTests(Secp256K1 &secp) {
  // Opposite wild points, signed centered keys, repeats and false hash matches.
  for(int value: {7,-7}) {
    Int key((uint64_t)std::abs(value)); if(value<0) key.ModNegK1order();
    Point target=secp.ComputePublicKey(&key);
    Int scalar((uint64_t)247),first(scalar),second(scalar),candidate;
    first.ModSubK1order(&key);
    second.ModNegK1order(); second.ModSubK1order(&key);
    Require(NikolaevWildCollision(&secp,target,first,second,candidate),"opposite wild collision recovers key");
    Require(candidate.IsEqual(&key),"wild collision centered sign");
    Point point=secp.ComputePublicKey(&scalar);
    Require(NikolaevDP(point.x.bits64[0],point.x.bits64[1],8),"constructed wild point is DP8");
    HashTable table;
    Require(table.Add(&point.x,&first,WILD)==ADD_OK,"first wild DP inserted");
    Require(table.Add(&point.x,&second,WILD)==ADD_COLLISION && table.kType==WILD,"opposite wild DP survives table packing");
    Require(NikolaevWildCollision(&secp,target,table.kDist,second,candidate),"recover from stored wild distance");
    Require(!NikolaevWildCollision(&secp,target,first,first,candidate),"identical wild distance rejected");
    Int one((uint64_t)1); second.ModAddK1order(&one);
    Require(!NikolaevWildCollision(&secp,target,first,second,candidate),"false wild collision rejected");
  }
  Point zero; zero.Clear();
  Point negative(secp.G); negative.y.ModNeg();
  std::vector<Point> a={zero,secp.G,secp.G,secp.G,zero};
  std::vector<Point> b={secp.G,zero,secp.G,negative,zero};
  std::vector<Point> expected;
  for(size_t i=0;i<a.size();i++) expected.push_back(NikolaevAdd(&secp,a[i],b[i]));
  NikolaevWalk::BatchAdd(&secp,a,b);
  for(size_t i=0;i<a.size();i++) Require(a[i].equals(expected[i]),"batch addition exceptional inputs");

  Int start((uint64_t)0),end(UINT64_MAX),secret((uint64_t)65537);
  Point target=secp.ComputePublicKey(&secret);
  NikolaevDomain domain(start,end,0.25);
  NikolaevWalkConfig config(&secp,domain,target,8);
  NikolaevWalk walk(config,1234,32);
  for(unsigned i=0;i<128;i++) {
    walk.Step(8);
    Require(walk.Validate(),"point = aG + bQ invariant during walks and cycle escapes");
    for(auto &trap:walk.traps) {
      Point point=secp.ComputePublicKey(&trap.distance);
      if(trap.type) point=NikolaevAdd(&secp,point,target);
      Require(point.x.IsEqual(&trap.point.x),"normalized trap coefficient");
    }
  }
  Require(walk.escapes>0,"two-cycle escape exercised");
  Require(walk.seeds>32 && walk.seeds<walk.operations/4,"sparse restarts replace scalar sampling");

  // Tame and wild representations of exactly the same group element must
  // follow the same route, including sign changes and cycle escape.
  NikolaevWalk joined(config,42,2);
  for(unsigned i=0;i<2;i++) {
    auto &state=joined.states[i];
    state.distance.SetInt32(1234567); state.point=secp.ComputePublicKey(&state.distance);
    if(i) state.distance.ModSubK1order(&secret);
    state.type=i; state.sign=i?1:0; state.restart=false;
    NikolaevWalk::Canonical(state);
  }
  bool terminated=false;
  for(unsigned i=0;i<10000;i++) {
    joined.Step(8);
    Require(joined.states[0].point.equals(joined.states[1].point),"coalescence independent of herd and coefficient");
    Require(joined.Validate(),"coalesced coefficient invariants");
    Require(joined.states[0].restart==joined.states[1].restart,"coalesced walks terminate together");
    if(joined.states[0].restart) { terminated=true; break; }
  }
  Require(terminated,"coalesced walks finish");

  // Enter both sides of a genuine two-cycle. The deterministic escape must
  // take them to the same point rather than depend on their path history.
  bool foundCycle=false;
  for(uint64_t scalar=1;scalar<2048 && !foundCycle;scalar++) {
    NikolaevWalk::State first;
    first.distance.SetInt32((uint32_t)scalar); first.point=secp.ComputePublicKey(&first.distance);
    first.restart=false; NikolaevWalk::Canonical(first);
    unsigned j=NikolaevWalkConfig::Index(first.point);
    NikolaevWalk::State second(first);
    second.point=NikolaevAdd(&secp,first.point,config.jump[j]);
    second.distance.ModAddK1order(&config.distance[j]);
    bool flip=!second.point.isZero() && (second.point.y.bits64[0]&1);
    NikolaevWalk::Canonical(second);
    if(!flip || NikolaevWalkConfig::Index(second.point)!=j) continue;
    NikolaevWalk cycle(config,99,2);
    cycle.states[0]=first; cycle.states[1]=second;
    cycle.Step(48);
    Require(cycle.escapes==2 && cycle.states[0].point.equals(cycle.states[1].point),"two-cycle canonical escape point");
    Require(cycle.Validate(),"two-cycle escape coefficients"); foundCycle=true;
  }
  Require(foundCycle,"two-cycle fixture");

  // Walks may arrive with different cycle histories. Compare their eventual
  // DP, allowing one to discover and escape a fruitless cycle earlier.
  uint64_t longEscapes=0;
  for(unsigned trial=0;trial<40;trial++) {
    NikolaevWalk first(config,1000+trial,1),second(config,2000+trial,1);
    for(unsigned i=0;i<30;i++) first.Step(48);
    second.states[0]=first.states[0];
    second.states[0].type=1; second.states[0].sign=1;
    second.states[0].distance.ModSubK1order(&secret);
    second.states[0].historySize=second.states[0].historyNext=0;
    second.states[0].age=0;
    Point endpoints[2];
    NikolaevWalk *pair[2]={&first,&second};
    for(unsigned k=0;k<2;k++) {
      bool hit=false;
      for(unsigned i=0;i<100000 && !hit;i++) {
        pair[k]->Step(12);
        if(!pair[k]->traps.empty()) { endpoints[k]=pair[k]->traps[0].point; hit=true; }
        else Require(!pair[k]->states[0].restart,"joined walk unexpectedly exhausted before DP");
      }
      Require(hit && pair[k]->Validate(),"joined route reaches a valid DP");
      longEscapes+=pair[k]->escapes;
    }
    Require(endpoints[0].equals(endpoints[1]),"different histories rejoin at the same DP");
  }
  Require(longEscapes>100,"cycle-rich coalescence routes exercised");

  // Exercise full-width coefficients, including values which do not fit the
  // original 128-bit distance format. The walk engine must not truncate them.
  Int highStart((uint64_t)1),highWidth((uint64_t)1);
  highStart.ShiftL(160); highWidth.ShiftL(139);
  Int highEnd(highStart); highEnd.Add(&highWidth); highEnd.SubOne();
  NikolaevDomain highDomain(highStart,highEnd,0.25);
  NikolaevWalkConfig highConfig(&secp,highDomain,target,50);
  NikolaevWalk highWalk(highConfig,4321,16);
  for(unsigned i=0;i<32;i++) {
    highWalk.Step(50);
    Require(highWalk.Validate(),"wide interval walk coefficients");
  }

  std::string saved=Snapshot(walk);
  FILE *file=tmpfile(); Require(file!=NULL,"restore file");
  Require(fwrite(saved.data(),saved.size(),1,file)==1,"write restore state"); rewind(file);
  NikolaevWalk restored(config,999,1);
  Require(restored.Load(file),"restore positions, signs, history and RNG"); fclose(file);
  for(unsigned i=0;i<64;i++) {
    walk.Step(4); restored.Step(4);
    Require(Snapshot(walk)==Snapshot(restored),"resumed future route and reseeding are identical");
  }
  file=tmpfile(); Require(file!=NULL,"truncated restore file");
  Require(fwrite(saved.data(),saved.size()-1,1,file)==1,"write truncated state"); rewind(file);
  Require(!restored.Load(file),"truncated walker state rejected"); fclose(file);

  std::mt19937_64 random(987);
  unsigned matches=0;
  for(unsigned i=0;i<100000;i++) {
    uint64_t low=random(),high=random();
    if(NikolaevDP(low,high,8)) matches++;
    bool previous=true;
    for(unsigned bits=0;bits<=59;bits++) {
      bool dp=NikolaevDP(low,high,bits);
      Require(!dp || previous,"increasing DP bits keeps a nested subset"); previous=dp;
    }
  }
  Require(matches>300 && matches<490,"DP density");
}

int main(int argc,char **argv) {
  Secp256K1 secp;
  secp.Init();
  if(argc==6 && !strcmp(argv[1],"--fixture")) {
    Int start,end,key;
    start.SetBase16(argv[3]); end.SetBase16(argv[4]); key.SetBase16(argv[5]);
    Point point=secp.ComputePublicKey(&key);
    FILE *file=fopen(argv[2],"w"); Require(file!=NULL,"fixture file");
    fprintf(file,"%s\n%s\n%s\n",start.GetBase16().c_str(),end.GetBase16().c_str(),
            secp.GetPublicKeyHex(true,point).c_str());
    fclose(file); return 0;
  }
  Int start((uint64_t)0),end((uint64_t)65535);
  NikolaevDomain domain(start,end,0.25);
  Require(domain.half.GetInt32()==32768 && domain.center.GetInt32()==32768,"even N and center");
  Require(domain.radius.GetInt32()==4096,"tau wild radius");
  std::mt19937_64 random(123);
  bool negative=false,positive=false;
  for(int i=0;i<2000;i++) {
    Int tame=domain.Sample(false,random,secp.order);
    Require(tame.IsLowerOrEqual(&domain.half),"tame outside its fundamental domain");
    Int wild=domain.Sample(true,random,secp.order);
    if(wild.bits64[3] & (UINT64_C(1)<<63)) { wild.ModNegK1order(); negative=true; }
    else positive=true;
    Require(wild.IsLowerOrEqual(&domain.radius),"wild outside tau interval");
  }
  Require(negative && positive,"wild sampling signs");
  for(double tau: {0.0,-1.0,2.1,(double)INFINITY,(double)NAN}) {
    bool rejected=false;
    try { NikolaevDomain invalid(start,end,tau); } catch(const std::invalid_argument&) { rejected=true; }
    Require(rejected,"invalid tau accepted");
  }
  Int zero((uint64_t)0),one((uint64_t)1),last(secp.order); last.SubOne();
  std::vector<Int> values={zero,one,last,secp.order};
  for(int bit: {31,63,64,100,127,128,191,250}) {
    Int value(one); value.ShiftL(bit); values.push_back(value);
  }
  for(int i=0;i<16;i++) values.push_back(NikolaevDomain::Uniform(last,random));
  std::vector<uint64_t> table=NikolaevGeneratorTable(&secp);
  for(Int value:values) {
    uint64_t x[4],y[4],z[4];
    NikolaevMath::Multiply<HostField>(value.bits64,table.data(),x,y,z);
    Point result=Affine(x,y,z);
    Point expected=secp.ComputePublicKey(&value);
    if(expected.isZero()) expected.Clear();
    if(!result.equals(expected)) fprintf(stderr,"Scalar %s\nGot %s\nExpected %s\n",
      value.GetBase16().c_str(),result.toString().c_str(),expected.toString().c_str());
    Require(result.equals(expected),"CUDA scalar multiplication formulas differ from CPU");
  }
  uint64_t x[4],y[4],z[4]={1,0,0,0};
  memcpy(x,secp.G.x.bits64,32); memcpy(y,secp.G.y.bits64,32);
  NikolaevMath::AddMixed<HostField>(x,y,z,secp.G.x.bits64,secp.G.y.bits64);
  Point doubled=Affine(x,y,z),expected=secp.DoubleDirect(secp.G);
  Require(doubled.equals(expected),"mixed doubling special case");
  Int negY(secp.G.y); negY.ModNeg();
  memcpy(x,secp.G.x.bits64,32); memcpy(y,secp.G.y.bits64,32);
  z[0]=1; z[1]=z[2]=z[3]=0;
  NikolaevMath::AddMixed<HostField>(x,y,z,secp.G.x.bits64,negY.bits64);
  Require(NikolaevMath::Zero(z),"opposite point special case");
  std::vector<Point> zeros=NikolaevPublicKeys(&secp,{zero,one});
  Require(zeros[0].isZero() && zeros[1].equals(secp.G),"batched scalar zero");
  Point negG(secp.G); negG.y.ModNeg();
  Point infinity=NikolaevAdd(&secp,secp.G,negG);
  Require(infinity.isZero(),"CPU opposite point special case");
  WalkTests(secp);
  DeviceWalkTests(secp);
  printf("Nikolaev domain, DP walks, coalescence, checkpoint and CUDA start/walk host tests OK\n");
}
