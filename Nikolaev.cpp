#include "Kangaroo.h"
#include "NikolaevWalk.h"
#include "Timer.h"
#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#ifdef WITHGPU
#include "GPU/GPUNikolaev.h"
#endif

static volatile sig_atomic_t nikolaevInterrupted=0;
static void NikolaevInterrupt(int) { nikolaevInterrupted=1; }

void Kangaroo::EnableNikolaev(double tau) {
  if(!std::isfinite(tau) || tau < 1.0/4294967296.0 || tau>2) {
    fprintf(stderr,"Nikolaev tau must be finite and in [2^-32,2].\n");
    exit(EXIT_FAILURE);
  }
  nikolaevMode=true;
  workFormatKnown=true;
  nikolaevTau=std::llround(tau*4294967296.0)/4294967296.0;
}

void Kangaroo::SetNikolaevMaxDP(uint64_t maximum) {
  if(!nikolaevMode || maximum<16 || maximum>(UINT64_C(1)<<30)) {
    fprintf(stderr,"-dpmax requires Nikolaev mode and a point limit between 16 and 1073741824.\n");
    exit(EXIT_FAILURE);
  }
  nikolaevMaxDP=maximum;
}

bool Kangaroo::SaveNikolaev(uint64_t totalCount,double totalTime,const std::vector<NikolaevWalk*> &engines) {
  std::string temporary=workFile+".tmp";
  FILE *file=fopen(temporary.c_str(),"wb");
  if(!file) { fprintf(stderr,"Cannot create %s\n",temporary.c_str()); return false; }
  uint64_t walks=0;
  for(const auto *engine:engines) walks+=engine->states.size();
  bool ok=SaveHeader(temporary,file,HEADW,totalCount,totalTime);
  if(ok) {
    hashTable.SaveTable(file,0,HASH_SIZE,false);
    uint32_t groups=(uint32_t)engines.size();
    ok=fwrite(&walks,sizeof(walks),1,file)==1 && fwrite(&groups,sizeof(groups),1,file)==1;
    try {
      for(const auto *engine:engines) if(ok) ok=engine->Save(file);
    } catch(const std::exception &error) {
      fprintf(stderr,"Nikolaev checkpoint: %s\n",error.what()); ok=false;
    }
    ok=ok && !ferror(file);
  }
  if(fclose(file)!=0) ok=false;
  if(ok) {
#ifdef WIN64
    ok=MoveFileExA(temporary.c_str(),workFile.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)!=0;
#else
    ok=rename(temporary.c_str(),workFile.c_str())==0;
#endif
  }
  if(!ok) fprintf(stderr,"Nikolaev checkpoint could not be saved: %s\n",temporary.c_str());
  else printf("\nSaveWork: %s [Nikolaev steps: %llu, DP: %llu, walks: %llu]\n",workFile.c_str(),
    (unsigned long long)totalCount,(unsigned long long)hashTable.GetNbItem(),
    (unsigned long long)walks);
  return ok;
}

// Keep the nested DP subset, releasing both discarded entries and spare bucket
// pointers. The point map is unchanged, so retained traps still join old walks.
static uint64_t ThinNikolaevTable(HashTable &table,unsigned bits) {
  uint64_t count=0;
  for(unsigned h=0;h<HASH_SIZE;h++) {
    HASH_ENTRY &bucket=table.E[h];
    uint32_t size=0;
    for(uint32_t i=0;i<bucket.nbItem;i++) {
      ENTRY *entry=bucket.items[i];
      if(NikolaevDP(entry->x.i64[0],entry->x.i64[1],bits)) bucket.items[size++]=entry;
      else free(entry);
    }
    bucket.nbItem=size; count+=size;
    if(size==0) { free(bucket.items); bucket.items=NULL; bucket.maxItem=0; }
    else if(bucket.maxItem>size+1) {
      ENTRY **items=(ENTRY**)realloc(bucket.items,(size+1)*sizeof(ENTRY*));
      if(items) { bucket.items=items; bucket.maxItem=size+1; }
    }
  }
  return count;
}

bool Kangaroo::LoadNikolaevTable(FILE *file,unsigned bits) {
  hashTable.Reset();
  uint64_t total=0;
  bool ok=bits<=59;
  for(unsigned h=0;h<HASH_SIZE && ok;h++) {
    uint32_t count=0,capacity=0;
    ok=fread(&count,sizeof(count),1,file)==1 && fread(&capacity,sizeof(capacity),1,file)==1 &&
       count<=capacity && (uint64_t)capacity<=(uint64_t)count+16 && total+count<=nikolaevMaxDP;
    if(!ok) break;
    total+=count;
    HASH_ENTRY &bucket=hashTable.E[h];
    if(capacity) {
      bucket.items=(ENTRY**)malloc((size_t)capacity*sizeof(ENTRY*));
      if(!bucket.items) { ok=false; break; }
      bucket.maxItem=capacity;
    }
    for(uint32_t i=0;i<count;i++) {
      ENTRY value;
      ok=fread(&value,ENTRY_SIZE,1,file)==1 && NikolaevDP(value.x.i64[0],value.x.i64[1],bits);
      if(i && ok) {
        const int128_t &previous=bucket.items[i-1]->x;
        ok=previous.i64[1]<value.x.i64[1] ||
           (previous.i64[1]==value.x.i64[1] && previous.i64[0]<value.x.i64[0]);
      }
      if(!ok) break;
      ENTRY *entry=(ENTRY*)malloc(sizeof(ENTRY));
      if(!entry) { ok=false; break; }
      *entry=value; bucket.items[bucket.nbItem++]=entry;
    }
  }
  if(!ok) {
    fprintf(stderr,"Invalid, oversized or truncated Nikolaev DP table\n");
    hashTable.Reset();
  }
  return ok;
}

void Kangaroo::CheckNikolaevWorkFile(std::string &fileName) {
  if(!LoadWork(fileName)) exit(EXIT_FAILURE);
  InitRange(); keyIdx=0; InitSearchKey();
  uint64_t wrong=0,count=hashTable.GetNbItem();
  for(unsigned h=0;h<HASH_SIZE;h++) if(hashTable.E[h].nbItem)
    wrong+=CheckHash(h,hashTable.E[h].nbItem,&hashTable,NULL);
  bool ok=wrong==0;
  try {
    NikolaevDomain domain(rangeStart,rangeEnd,nikolaevTau);
    NikolaevWalkConfig config(secp,domain,keyToSearch,nikolaevJumpDP);
    uint32_t groups=0;
    if(fread(&groups,sizeof(groups),1,fRead)!=1 || groups==0 || groups>1024) ok=false;
    uint64_t walks=0;
    for(unsigned i=0;i<groups && ok;i++) {
      NikolaevWalk engine(config,0,1);
      ok=engine.Load(fRead); walks+=engine.states.size();
    }
    ok=ok && walks==(uint64_t)nbLoadedWalk && fgetc(fRead)==EOF && !ferror(fRead);
  } catch(const std::exception &error) { fprintf(stderr,"%s\n",error.what()); ok=false; }
  fclose(fRead); fRead=NULL;
  if(!ok) {
    fprintf(stderr,"Nikolaev checkpoint check FAILED (%llu wrong DP; walker state checked).\n",(unsigned long long)wrong);
    exit(EXIT_FAILURE);
  }
  printf("Nikolaev checkpoint check OK (%llu DP, %llu walks, RNG and cycle history).\n",
    (unsigned long long)count,(unsigned long long)nbLoadedWalk);
}

void Kangaroo::RunNikolaev(int nbThread,std::vector<int> gpuId) {
  const double runStart=Timer::get_tick();
  const double resumedTime=offsetTime;
  if(clientMode || splitWorkfile || saveKangarooByServer) {
    fprintf(stderr,"Nikolaev DP walks support local CPU/CUDA workers; network work is not implemented.\n");
    exit(EXIT_FAILURE);
  }
  const unsigned gpuWorkers=useGpu?(unsigned)gpuId.size():0;
#ifndef WITHGPU
  if(useGpu) { fprintf(stderr,"Rebuild with gpu=1 for Nikolaev CUDA walks.\n"); exit(EXIT_FAILURE); }
#endif
  if(nbThread<0 || nbThread>1024 || (nbThread==0 && gpuWorkers==0) ||
     gpuWorkers>16 || nbThread+(int)gpuWorkers>1024 || !std::isfinite(maxStep) || maxStep<0 || initDPSize>59 || initDPSize<-1) {
    fprintf(stderr,"Nikolaev requires 1..1024 workers in total (CPU threads may be 0 with -gpu), -d 0..59 (or auto), and a finite nonnegative -m.\n");
    exit(EXIT_FAILURE);
  }
  for(unsigned i=0;i<gpuWorkers;i++) if(gpuId[i]<0 || std::find(gpuId.begin(),gpuId.begin()+i,gpuId[i])!=gpuId.begin()+i) {
    fprintf(stderr,"Nikolaev CUDA device IDs must be nonnegative and unique.\n"); exit(EXIT_FAILURE);
  }
  const int workerCount=nbThread+(int)gpuWorkers;
  if(rangeEnd.IsGreaterOrEqual(&secp->order) || rangeStart.IsNegative()) {
    fprintf(stderr,"Nikolaev range must lie between 0 and the curve order minus one.\n");
    exit(EXIT_FAILURE);
  }
  InitRange();
  std::unique_ptr<NikolaevDomain> domain;
  try { domain.reset(new NikolaevDomain(rangeStart,rangeEnd,nikolaevTau)); }
  catch(const std::exception &error) { fprintf(stderr,"%s\n",error.what()); exit(EXIT_FAILURE); }
  nikolaevTau=domain->tau;
  const double model=domain->ModelSamples();
  bool loading=fRead!=NULL;
  const unsigned lanes=domain->radius.GetBitLength()<24 ? 32 : 256;
  // Avoid a scalar multiplication for every step on smaller problems while
  // keeping the parallel DP waiting overhead well below the model count.
  double automatic=(std::max)(0.0,ceil(log2(model/(double)nikolaevMaxDP)));
  const double activeWalks=(double)nbThread*lanes+(double)gpuWorkers*4096;
  automatic=(std::max)(automatic,floor(0.5*log2(model/activeWalks)));
  const unsigned initialDP=initDPSize<0 ? (unsigned)automatic : (unsigned)initDPSize;
  if(initialDP>59) { fprintf(stderr,"Nikolaev automatic DP threshold exceeds 59 bits; increase -dpmax or use an explicit -d.\n"); exit(EXIT_FAILURE); }
  if(!loading) nikolaevJumpDP=initialDP;
  dpSize=initialDP;
  printf("DP bits: %u (mean spacing 2^%u), jump table DP bits: %u\n",dpSize,dpSize,nikolaevJumpDP);
  printf("Algorithm: Nikolaev / Gaudry-Schost DP walks, tau=%.10g\n",nikolaevTau);
  printf("DP table limit: %llu points; threshold increases automatically at the limit.\n",(unsigned long long)nikolaevMaxDP);
  printf("Avg uses the uniform-sample model; the actual walk constant is heuristic.\n");
  printf("CPU workers: %d, CUDA workers: %u\n",nbThread,gpuWorkers);
  nikolaevInterrupted=0;
  typedef void (*SignalHandler)(int);
  SignalHandler previous=signal(SIGINT,NikolaevInterrupt);
  bool failed=false;
  for(;keyIdx<keysToSearch.size();keyIdx++) {
    InitSearchKey(); endOfSearch=false;
    if(keyToSearch.isZero()) {
      Int center(domain->center); Output(&center,'N',0); endOfSearch=true;
      if(fRead) { fclose(fRead); fRead=NULL; }
      loading=false;
      hashTable.Reset(); offsetCount=0; offsetTime=0;
      continue;
    }
    NikolaevWalkConfig config(secp,*domain,keyToSearch,nikolaevJumpDP);
    std::vector<std::unique_ptr<NikolaevWalk>> engines;
    std::vector<NikolaevWalk*> enginePointers;
    auto createEngine=[&](unsigned index,uint64_t seed,unsigned walks)->std::unique_ptr<NikolaevWalk> {
#ifdef WITHGPU
      if(index<gpuWorkers) return std::unique_ptr<NikolaevWalk>(new GPUNikolaevWalk(config,seed,gpuId[index],walks));
#endif
      return std::unique_ptr<NikolaevWalk>(new NikolaevWalk(config,seed,walks));
    };
    try {
      if(loading) {
        uint32_t groups=0;
        if(fread(&groups,sizeof(groups),1,fRead)!=1 || groups==0 || groups>1024)
          throw std::runtime_error("Invalid Nikolaev checkpoint walk groups");
        uint64_t walks=0;
        for(unsigned i=0;i<groups;i++) {
          std::unique_ptr<NikolaevWalk> engine=createEngine(i,0,1);
          if(!engine->Load(fRead)) throw std::runtime_error("Invalid or truncated Nikolaev walk state");
          walks+=engine->states.size(); engines.push_back(std::move(engine));
        }
        if(walks!=(uint64_t)nbLoadedWalk || fgetc(fRead)!=EOF || ferror(fRead))
          throw std::runtime_error("Invalid Nikolaev checkpoint walk count or trailing data");
        fclose(fRead); fRead=NULL; nbLoadedWalk=0; loading=false;
        printf("Restored %llu active walks and their random generators.\n",(unsigned long long)walks);
      }
      while(engines.size()<(size_t)workerCount) {
        uint64_t seed=(uint64_t)Timer::getSeed32() ^ (UINT64_C(0x9e3779b97f4a7c15)*(engines.size()+1));
        engines.push_back(createEngine((unsigned)engines.size(),seed,engines.size()<gpuWorkers?4096:lanes));
      }
    } catch(const std::exception &error) {
      fprintf(stderr,"%s\n",error.what()); failed=true; break;
    }
    for(auto &engine:engines) enginePointers.push_back(engine.get());
    std::vector<std::unique_ptr<std::mutex>> engineMutexes;
    for(size_t i=0;i<engines.size();i++) engineMutexes.emplace_back(new std::mutex);
    std::mutex tableMutex;
    std::atomic<bool> stop(false),workerFailed(false);
    std::atomic<int> alive(0);
    std::atomic<unsigned> currentDP(dpSize);
    std::atomic<uint64_t> steps(0),dead(0),gpuSteps(0);
    uint64_t stored=ThinNikolaevTable(hashTable,dpSize);
    uint64_t tameWild=0,wildWild=0,wildUseful=0,tameTame=0,duplicates=0;
    auto thin=[&]() {
      while(stored>=nikolaevMaxDP && dpSize<59) {
        dpSize++; stored=ThinNikolaevTable(hashTable,dpSize); currentDP.store(dpSize,std::memory_order_relaxed);
        printf("\nDP threshold: %u bits, retained %llu points (limit %llu).\n",dpSize,
          (unsigned long long)stored,(unsigned long long)nikolaevMaxDP);
      }
      if(stored>=nikolaevMaxDP) throw std::runtime_error("Nikolaev DP limit reached at the maximum threshold");
    };
    try { thin(); }
    catch(const std::exception &error) { fprintf(stderr,"%s\n",error.what()); failed=true; break; }
    double start=Timer::get_tick(),lastSave=start,lastReport=start;
    std::vector<std::thread> workers;
    auto save=[&]() {
      // Workers acquire their own state lock before the table lock. Holding
      // every state lock gives one consistent snapshot of traps and positions.
      std::vector<std::unique_lock<std::mutex>> locks;
      for(auto &mutex:engineMutexes) locks.emplace_back(*mutex);
      std::lock_guard<std::mutex> guard(tableMutex);
      return SaveNikolaev(offsetCount+steps.load(),offsetTime+Timer::get_tick()-start,enginePointers);
    };
    auto worker=[&](int id) {
      try {
        while(!stop.load(std::memory_order_relaxed)) {
          for(size_t group=id;group<engines.size() && !stop.load(std::memory_order_relaxed);group+=workerCount) {
            std::lock_guard<std::mutex> stateGuard(*engineMutexes[group]);
            NikolaevWalk &engine=*engines[group];
            uint64_t oldOps=engine.operations,oldDead=engine.dead+engine.escapes;
            engine.Step(currentDP.load(std::memory_order_relaxed));
            uint64_t total=steps.fetch_add(engine.operations-oldOps,std::memory_order_relaxed)+engine.operations-oldOps;
            if(engine.IsGPU()) gpuSteps.fetch_add(engine.operations-oldOps,std::memory_order_relaxed);
            dead.fetch_add(engine.dead+engine.escapes-oldDead,std::memory_order_relaxed);
            if(!engine.traps.empty()) {
              std::lock_guard<std::mutex> tableGuard(tableMutex);
              for(auto &trap:engine.traps) {
                if(endOfSearch) break;
                if(trap.point.isZero()) {
                  if(trap.type==WILD) {
                    Int candidate(trap.distance); candidate.ModNegK1order(); candidate.ModAddK1order(&domain->center);
                    if(!candidate.IsLower(&rangeStart) && !candidate.IsGreater(&rangeEnd) && Output(&candidate,'N',0)) endOfSearch=true;
                  }
                } else if(NikolaevDP(trap.point.x.bits64[0],trap.point.x.bits64[1],dpSize)) {
                  int status=hashTable.Add(&trap.point.x,&trap.distance,trap.type);
                  if(status==ADD_OK) { stored++; thin(); }
                  else if(status==ADD_COLLISION && hashTable.kType!=trap.type) {
                    tameWild++;
                    CollisionCheck(&hashTable.kDist,hashTable.kType,&trap.distance,trap.type);
                  }
                  else if(status==ADD_COLLISION && trap.type==WILD) {
                    wildWild++;
                    Int candidate;
                    if(NikolaevWildCollision(secp,keyToSearch,hashTable.kDist,trap.distance,candidate)) {
                      candidate.ModAddK1order(&domain->center);
                      if(!candidate.IsLower(&rangeStart) && !candidate.IsGreater(&rangeEnd) && Output(&candidate,'N',0)) {
                        endOfSearch=true; wildUseful++;
                      }
                    }
                    if(!endOfSearch) dead.fetch_add(1,std::memory_order_relaxed);
                  }
                  else {
                    if(status==ADD_COLLISION) tameTame++;
                    if(status==ADD_DUPLICATE) duplicates++;
                    dead.fetch_add(1,std::memory_order_relaxed);
                  }
                }
              }
              if(endOfSearch) stop.store(true,std::memory_order_relaxed);
            }
            if(maxStep>0 && (double)offsetCount+(double)total>=model*maxStep)
              stop.store(true,std::memory_order_relaxed);
          }
        }
      } catch(const std::exception &error) {
        std::lock_guard<std::mutex> guard(tableMutex);
        fprintf(stderr,"Nikolaev worker failed: %s\n",error.what());
        workerFailed.store(true); stop.store(true);
      }
      alive.fetch_sub(1);
    };
    for(int i=0;i<workerCount;i++) {
      alive.fetch_add(1);
      try { workers.emplace_back(worker,i); }
      catch(const std::exception &error) {
        alive.fetch_sub(1); fprintf(stderr,"Cannot start Nikolaev worker: %s\n",error.what());
        workerFailed.store(true); stop.store(true); break;
      }
    }
    struct RateSample { uint64_t count,gpuCount; double seconds; };
    const size_t rateWindow=8;
    RateSample recent[rateWindow]={};
    size_t rateIndex=0;
    uint64_t lastSteps=0,lastGpuSteps=0;
    int statusWidth=0;
    while(alive.load()>0) {
      Timer::SleepMillis(100);
      if(nikolaevInterrupted) stop.store(true);
      double now=Timer::get_tick();
      if(!workFile.empty() && now-lastSave>=saveWorkPeriod) {
        if(!save()) { workerFailed.store(true); stop.store(true); }
        lastSave=Timer::get_tick();
      }
      if(now-lastReport<2) continue;
      uint64_t currentSteps=steps.load(std::memory_order_relaxed);
      uint64_t currentGpuSteps=gpuSteps.load(std::memory_order_relaxed);
      HashTable::MemoryUsage memory;
      { std::lock_guard<std::mutex> guard(tableMutex); memory=hashTable.GetMemoryUsage(); }
      now=Timer::get_tick();
      recent[rateIndex]={currentSteps-lastSteps,currentGpuSteps-lastGpuSteps,now-lastReport}; rateIndex=(rateIndex+1)%rateWindow;
      uint64_t windowSteps=0,windowGpuSteps=0; double windowTime=0;
      for(size_t i=0;i<rateWindow;i++) { windowSteps+=recent[i].count; windowGpuSteps+=recent[i].gpuCount; windowTime+=recent[i].seconds; }
      double rate=windowTime>0?(double)windowSteps/windowTime:0;
      double gpuRate=windowTime>0?(double)windowGpuSteps/windowTime:0;
      double count=(double)offsetCount+(double)currentSteps;
      char countText[32]="0";
      if(count>0) snprintf(countText,sizeof(countText),"2^%.2f",log2(count));
      std::string average="N/A";
      if(rate>0 && std::isfinite(model/rate)) average="~"+GetTimeStr(model/rate);
      char status[512];
      snprintf(status,sizeof(status),"[%.2f MK/s][GPU %.2f MK/s][Count %s][Dead %llu][%s (Avg %s)][%s]",
        rate/1000000.0,gpuRate/1000000.0,countText,(unsigned long long)dead.load(std::memory_order_relaxed),
        GetTimeStr(offsetTime+now-start).c_str(),average.c_str(),memory.ToString().c_str());
      printf("\r%-*s",statusWidth,status); fflush(stdout); statusWidth=(int)strlen(status);
      lastSteps=currentSteps; lastGpuSteps=currentGpuSteps; lastReport=now;
    }
    for(auto &thread:workers) thread.join();
    if(!workFile.empty() && !workerFailed.load() && !save()) failed=true;
    uint64_t seedCount=0,cycleCount=0;
    for(auto &engine:engines) { seedCount+=engine->seeds; cycleCount+=engine->escapes; }
    printf("\nNikolaev: %llu new steps, %llu stored DP, %llu starts, %llu cycle escapes, %s\n",
      (unsigned long long)steps.load(),(unsigned long long)stored,(unsigned long long)seedCount,
      (unsigned long long)cycleCount,endOfSearch?"key found":(nikolaevInterrupted?"interrupted":"operation limit reached"));
    printf("Nikolaev collisions (this run): TW %llu, WW %llu (%llu useful), TT %llu, duplicates %llu\n",
      (unsigned long long)tameWild,(unsigned long long)wildWild,(unsigned long long)wildUseful,
      (unsigned long long)tameTame,(unsigned long long)duplicates);
    failed=failed||workerFailed.load();
    if(nikolaevInterrupted || failed) break;
    hashTable.Reset(); offsetCount=0; offsetTime=0;
    dpSize=initialDP;
  }
  if(fRead) { fclose(fRead); fRead=NULL; }
  if(previous!=SIG_ERR) signal(SIGINT,previous);
  if(failed) exit(EXIT_FAILURE);
  printf("\nDone: Total time %s \n",GetTimeStr(Timer::get_tick()-runStart+resumedTime).c_str());
}

void Kangaroo::CheckNikolaev(std::vector<int> gpuId) {
  std::vector<Int> scalars={Int((uint64_t)0),Int((uint64_t)1)};
  Int last(secp->order); last.SubOne(); scalars.push_back(last);
  std::mt19937_64 random(12345);
  for(int i=0;i<61;i++) scalars.push_back(NikolaevDomain::Uniform(last,random));
  std::vector<Point> cpu=NikolaevPublicKeys(secp,scalars);
  for(size_t i=0;i<cpu.size();i++) {
    Point expected=secp->ComputePublicKey(&scalars[i]);
    if(expected.isZero()) expected.Clear();
    if(!cpu[i].equals(expected)) { fprintf(stderr,"Nikolaev CPU arithmetic check failed at %zu\n",i); exit(EXIT_FAILURE); }
  }
  Int start((uint64_t)0),end(UINT64_MAX);
  NikolaevDomain domain(start,end,nikolaevTau);
  NikolaevWalkConfig config(secp,domain,secp->G,8);
  NikolaevWalk walk(config,12345,128);
  for(unsigned i=0;i<64;i++) {
    walk.Step(8);
    if(!walk.Validate()) { fprintf(stderr,"Nikolaev walk invariant check failed\n"); exit(EXIT_FAILURE); }
  }
#ifdef WITHGPU
  if(useGpu) {
    try {
      for(int device:gpuId) {
        GPUNikolaev sampler(secp,device);
        std::vector<Point> points=sampler.Generate(scalars);
        for(size_t i=0;i<points.size();i++) if(!points[i].equals(cpu[i]))
          throw std::runtime_error("CUDA scalar multiplication differs from CPU");
        NikolaevWalk reference(config,12345,128);
        GPUNikolaevWalk gpu(config,12345,device,128,1);
        for(unsigned step=0;step<128;step++) {
          unsigned bits=step<96?8:9;
          reference.Step(bits); gpu.Step(bits); gpu.Synchronize();
          if(!gpu.Validate(true) || gpu.operations!=reference.operations || gpu.dead!=reference.dead ||
             gpu.seeds!=reference.seeds || gpu.escapes!=reference.escapes || gpu.traps.size()!=reference.traps.size())
            throw std::runtime_error("CUDA walk invariant/counter mismatch");
          // Compare the complete portable checkpoint, including RNG and all cycle histories.
          FILE *a=tmpfile(),*b=tmpfile();
          if(!a || !b) {
            if(a) fclose(a); if(b) fclose(b);
            throw std::runtime_error("Cannot create CUDA check snapshots");
          }
          bool equal=reference.Save(a) && gpu.Save(b) && ftell(a)==ftell(b);
          rewind(a); rewind(b);
          int left=0,right=0;
          while(equal) {
            left=fgetc(a); right=fgetc(b);
            if(left!=right) equal=false;
            if(left==EOF || right==EOF) break;
          }
          equal=equal && !ferror(a) && !ferror(b);
          fclose(a); fclose(b);
          if(!equal) throw std::runtime_error("CUDA walk state/history/RNG differs from CPU");
          for(size_t i=0;i<reference.traps.size();i++) {
            auto &expected=reference.traps[i]; auto &actual=gpu.traps[i];
            if(expected.type!=actual.type || !expected.point.equals(actual.point) || !expected.distance.IsEqual(&actual.distance))
              throw std::runtime_error("CUDA trap differs from CPU");
          }
        }
        // Opposite wild walks must produce a useful host-side collision.
        GPUNikolaevWalk opposite(config,42,device,2,1);
        Int scalar((uint64_t)247),one((uint64_t)1);
        Point positive=secp->ComputePublicKey(&scalar),negative(positive); negative.y.ModNeg();
        for(unsigned i=0;i<2;i++) {
          auto &state=opposite.states[i]; state.point=i?negative:positive;
          state.distance=scalar; if(i) state.distance.ModNegK1order();
          state.distance.ModSubK1order(&one); state.type=WILD; state.sign=1;
          state.restart=false; NikolaevWalk::Canonical(state);
        }
        opposite.Step(0);
        if(opposite.traps.size()!=2) throw std::runtime_error("CUDA wild collision did not emit two traps");
        HashTable collision;
        auto &first=opposite.traps[0]; auto &second=opposite.traps[1]; Int recovered;
        if(collision.Add(&first.point.x,&first.distance,first.type)!=ADD_OK ||
           collision.Add(&second.point.x,&second.distance,second.type)!=ADD_COLLISION ||
           !NikolaevWildCollision(secp,config.target,collision.kDist,second.distance,recovered) || !recovered.IsEqual(&one))
          throw std::runtime_error("CUDA wild-wild collision recovery failed");
        // Exercise batched execution, restart flags and GPU -> CPU checkpoint portability.
        GPUNikolaevWalk batched(config,98765,device,128,64);
        for(unsigned batch=0;batch<16;batch++) {
          batched.Step(batch<8?8:9);
          if(!batched.Validate(true)) throw std::runtime_error("Batched CUDA walk invariant failed");
        }
        FILE *file=tmpfile();
        if(!file) throw std::runtime_error("Cannot create CUDA checkpoint check");
        bool ok=batched.Save(file); rewind(file);
        NikolaevWalk restored(config,0,1);
        ok=ok && restored.Load(file); fclose(file);
        if(!ok || !restored.Validate(true)) throw std::runtime_error("CUDA checkpoint cannot resume on CPU");
        file=tmpfile();
        if(!file) throw std::runtime_error("Cannot create CUDA resume check");
        ok=restored.Save(file); rewind(file);
        GPUNikolaevWalk resumed(config,0,device,1,1);
        ok=ok && resumed.Load(file); fclose(file);
        if(!ok) throw std::runtime_error("CPU checkpoint cannot resume on CUDA");
        restored.Step(9);
        resumed.Step(9); resumed.Synchronize();
        if(!restored.Validate(true) || !resumed.Validate(true)) throw std::runtime_error("CPU/CUDA checkpoint continuation failed");
        for(size_t i=0;i<restored.states.size();i++) if(!restored.states[i].point.equals(resumed.states[i].point) ||
            !restored.states[i].distance.IsEqual(&resumed.states[i].distance))
          throw std::runtime_error("CPU/CUDA resumed points differ");
        printf("Nikolaev CUDA device %d check OK (128 exact CPU steps, DP threshold change, WW, batches, CPU/CUDA checkpoints)\n",device);
      }
    } catch(const std::exception &error) {
      fprintf(stderr,"Nikolaev CUDA check failed: %s\n",error.what()); exit(EXIT_FAILURE);
    }
  }
#endif
  printf("Nikolaev CPU DP walk check OK (point/coefficient invariants, zero and order-1)\n");
}
