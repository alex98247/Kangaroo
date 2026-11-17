#include "SECPK1/Int.h"
#include <stdio.h>

static int failures = 0;

static void Expect(bool ok, const char *operation, size_t index) {
  if(!ok) {
    fprintf(stderr,"%s case %zu failed\n",operation,index);
    failures++;
  }
}

int main() {
  const uint64_t max = UINT64_MAX;
  const uint64_t highBit = UINT64_C(1) << 63;

  struct CarryCase {
    uint64_t a, b, result;
    unsigned char input, output;
  };
  const CarryCase additions[] = {
    {0,0,0,0,0},
    {max,0,max,0,0},
    {max,0,0,1,1},
    {max,1,0,0,1},
    {max,max,max,1,1},
    {highBit,highBit,0,0,1},
  };
  for(size_t i = 0; i < sizeof(additions)/sizeof(additions[0]); i++) {
    uint64_t result = additions[i].a;
    unsigned char carry = _addcarry_u64(additions[i].input,result,additions[i].b,&result);
    Expect(result == additions[i].result && carry == additions[i].output,"add with carry",i);
  }

  const CarryCase subtractions[] = {
    {0,0,0,0,0},
    {0,0,max,1,1},
    {0,1,max,0,1},
    {0,max,1,0,1},
    {0,max,0,1,1},
    {max,max,max,1,1},
    {max,max,0,0,0},
    {highBit,1,highBit-2,1,0},
  };
  for(size_t i = 0; i < sizeof(subtractions)/sizeof(subtractions[0]); i++) {
    uint64_t result = subtractions[i].a;
    unsigned char borrow = _subborrow_u64(subtractions[i].input,result,subtractions[i].b,&result);
    Expect(result == subtractions[i].result && borrow == subtractions[i].output,"subtract with borrow",i);
  }

  struct MultiplyCase {
    uint64_t a, b, lo, hi;
  };
  const MultiplyCase products[] = {
    {0,max,0,0},
    {1,max,max,0},
    {max,max,1,max-1},
    {highBit,2,0,1},
    {highBit,highBit,0,UINT64_C(0x4000000000000000)},
  };
  for(size_t i = 0; i < sizeof(products)/sizeof(products[0]); i++) {
    uint64_t hi;
    uint64_t lo = _umul128(products[i].a,products[i].b,&hi);
    Expect(lo == products[i].lo && hi == products[i].hi,"unsigned multiply",i);
  }

  struct SignedMultiplyCase {
    int64_t a, b;
    uint64_t lo, hi;
  };
  const SignedMultiplyCase signedProducts[] = {
    {-1,-1,1,0},
    {-1,2,max-1,max},
    {INT64_MIN,-1,highBit,0},
    {INT64_MIN,INT64_MIN,0,UINT64_C(0x4000000000000000)},
    {INT64_MIN,INT64_MAX,highBit,UINT64_C(0xc000000000000000)},
    {INT64_MAX,INT64_MAX,1,UINT64_C(0x3fffffffffffffff)},
  };
  for(size_t i = 0; i < sizeof(signedProducts)/sizeof(signedProducts[0]); i++) {
    int64_t hi;
    int64_t lo = _mul128(signedProducts[i].a,signedProducts[i].b,&hi);
    Expect((uint64_t)lo == signedProducts[i].lo && (uint64_t)hi == signedProducts[i].hi,"signed multiply",i);
  }

  struct DivideCase {
    uint64_t hi, lo, divisor, quotient, remainder;
  };
  const DivideCase divisions[] = {
    {0,0,1,0,0},
    {0,max,2,INT64_MAX,1},
    {1,0,3,UINT64_C(0x5555555555555555),1},
    {max-1,max,max,max,max-1},
    {1,max,highBit,3,highBit-1},
  };
  for(size_t i = 0; i < sizeof(divisions)/sizeof(divisions[0]); i++) {
    uint64_t remainder;
    uint64_t quotient = _udiv128(divisions[i].hi,divisions[i].lo,divisions[i].divisor,&remainder);
    Expect(quotient == divisions[i].quotient && remainder == divisions[i].remainder,"128-bit divide",i);
  }

  struct ShiftCase {
    unsigned char shift;
    uint64_t right, left;
  };
  const ShiftCase shifts[] = {
    {0,1,max},
    {1,highBit,max-1},
    {63,max-1,highBit},
    {64,1,max},
  };
  for(size_t i = 0; i < sizeof(shifts)/sizeof(shifts[0]); i++) {
    Expect(__shiftright128(1,max,shifts[i].shift) == shifts[i].right,"128-bit right shift",i);
    Expect(__shiftleft128(1,max,shifts[i].shift) == shifts[i].left,"128-bit left shift",i);
  }

  if(failures != 0)
    return 1;
  puts("Arithmetic edge cases OK");
  return 0;
}
