#include "Kangaroo.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef WIN64
#include <sys/wait.h>
#endif

static void Require(bool ok,const char *message) {
  if(!ok) {
    fprintf(stderr,"Distance test failed: %s\n",message);
    exit(1);
  }
}

static Int Distance(int bit) {
  Int value((uint64_t)0x12345);
  value.bits64[bit/64] |= UINT64_C(1) << (bit%64);
  return value;
}

static void RoundTrip(Int value,uint32_t type,bool negative) {
  if(negative) value.ModNegK1order();
  Int position((uint64_t)0);
  position.bits64[2] = 123;
  uint64_t hash;
  int128_t x;
  dist_t packed;
  HashTable::Convert(&position,&value,type,&hash,&x,&packed);
  Int decoded;
  uint32_t decodedType;
  HashTable::CalcDistAndType(packed,&decoded,&decodedType);
  Require(decoded.IsEqual(&value),"distance round trip lost bits");
  Require(decodedType == type && hash == 123,"metadata round trip");
  Require(((packed.i64[DIST_WORDS-1] & DIST_SIGN_MASK) != 0) == negative,"sign flag");
}

static void TableAndMerge() {
  HashTable *a = new HashTable();
  HashTable *b = new HashTable();
  Int x((uint64_t)7);
  Int d1 = Distance(DIST_WORDS == 4 ? 138 : 100);
  Int d2(d1);
  // Same low 128 bits in wide mode: comparing just the old two words fails.
  d2.bits64[DIST_WORDS == 4 ? 2 : 1]++;
  Require(a->Add(&x,&d1,TAME) == ADD_OK,"insert first distance");
  Require(b->Add(&x,&d2,TAME) == ADD_OK,"insert second distance");

  FILE *f1 = tmpfile();
  FILE *f2 = tmpfile();
  FILE *out = tmpfile();
  Require(f1 && f2 && out,"temporary files");
  a->SaveTable(f1,0,1,false);
  b->SaveTable(f2,0,1,false);
  Require(ftell(f1) == 8 + ENTRY_SIZE,"serialized entry size");
  rewind(f1);
  rewind(f2);
  Int decoded1,decoded2;
  uint32_t type1,type2,count,duplicates;
  int status = HashTable::MergeH(0,f1,f2,out,&count,&duplicates,&decoded1,&type1,&decoded2,&type2);
  Require(status == ADD_COLLISION && duplicates == 0,"merge compared only low distance words");
  Require(decoded1.IsEqual(&d1) && decoded2.IsEqual(&d2),"merged distances lost high words");
  Require(a->Add(&x,&d1,TAME) == ADD_DUPLICATE,"duplicate detection");
  Require(a->Add(&x,&d2,TAME) == ADD_COLLISION,"collision detection");

  rewind(f1);
  b->Reset();
  b->LoadTable(f1,0,1);
  HashTable::CalcDistAndType(b->E[0].items[0]->d,&decoded1,&type1);
  Require(decoded1.IsEqual(&d1),"save/load round trip");
  rewind(f1);
  a->SeekNbItem(f1,0,1);
  Require(ftell(f1) == 8 + ENTRY_SIZE,"entry seek stride");
  fclose(f1);
  fclose(f2);
  fclose(out);
  a->Reset();
  b->Reset();
  delete a;
  delete b;
}

static void OverflowRejected() {
#ifndef WIN64
  fflush(NULL);
  pid_t pid = fork();
  Require(pid >= 0,"fork overflow check");
  if(pid == 0) {
    freopen("/dev/null","w",stdout);
    Int value = Distance(DIST_MAG_BITS);
    Int position((uint64_t)0);
    uint64_t hash;
    int128_t x;
    dist_t d;
    HashTable::Convert(&position,&value,TAME,&hash,&x,&d);
    _exit(0);
  }
  int status;
  Require(waitpid(pid,&status,0) == pid,"wait overflow check");
  Require(WIFEXITED(status) && WEXITSTATUS(status) != 0,"overflow was silently truncated");
#endif
}

// A small, deterministic work file with valid curve points and high distances.
// This lets the executable's checker, merges and partitioning be tested without
// running a search against a real puzzle.
static void Fixture(Secp256K1 &secp,const char *path) {
  HashTable *table = new HashTable();
  Int start((uint64_t)1);
  start.ShiftL(MAX_INTERVAL_BITS > 139 ? 139 : 100);
  Int end(start);
  end.Add(&start);
  end.SubOne();
  Int relativeKey((uint64_t)42);
  Int key(start);
  key.Add(&relativeKey);
  Point publicKey = secp.ComputePublicKey(&key);
  for(int sign = 0; sign < 2; sign++) {
    for(uint32_t type = TAME; type <= WILD; type++) {
      Int distance = Distance(DIST_WORDS == 4 ? 138 : 99);
      distance.Add((uint64_t)(1 + 10*sign + type));
      if(sign) distance.ModNegK1order();
      Int scalar(distance);
      if(type == WILD) scalar.ModAddK1order(&relativeKey);
      Point position = secp.ComputePublicKey(&scalar);
      Require(table->Add(&position.x,&distance,type) == ADD_OK,"fixture insertion");
    }
  }
  FILE *file = fopen(path,"wb");
  Require(file != NULL,"create fixture");
  uint32_t magic = HEADW,version = 0,dp = 0;
  uint64_t count = 0;
  double elapsed = 0;
  fwrite(&magic,4,1,file);
  fwrite(&version,4,1,file);
  fwrite(&dp,4,1,file);
  fwrite(start.bits64,32,1,file);
  fwrite(end.bits64,32,1,file);
  fwrite(publicKey.x.bits64,32,1,file);
  fwrite(publicKey.y.bits64,32,1,file);
  fwrite(&count,8,1,file);
  fwrite(&elapsed,8,1,file);
  table->SaveTable(file,0,HASH_SIZE,false);
  fwrite(&count,8,1,file);
  Require(fclose(file) == 0,"flush fixture");
  table->Reset();
  delete table;
}

int main(int argc,char **argv) {
  Secp256K1 secp;
  secp.Init();
  if(argc == 3 && strcmp(argv[1],"--fixture") == 0) {
    Fixture(secp,argv[2]);
    return 0;
  }
  const int boundaries[] = {0,63,64,100,125,126,127,128,138,139,191,192,252,253};
  for(unsigned i = 0; i < sizeof(boundaries)/sizeof(boundaries[0]); i++) {
    if(boundaries[i] >= DIST_MAG_BITS) continue;
    for(uint32_t type = TAME; type <= WILD; type++) {
      RoundTrip(Distance(boundaries[i]),type,false);
      RoundTrip(Distance(boundaries[i]),type,true);
    }
  }
  Int maximum((uint64_t)0);
  for(int i = 0; i < DIST_WORDS; i++) maximum.bits64[i] = UINT64_MAX;
  maximum.bits64[DIST_WORDS-1] &= DIST_MAG_MASK;
  RoundTrip(maximum,TAME,false);
  RoundTrip(maximum,WILD,true);
  TableAndMerge();
  OverflowRejected();
  printf("Distance tests OK (%d-bit storage)\n",64*DIST_WORDS);
  return 0;
}
