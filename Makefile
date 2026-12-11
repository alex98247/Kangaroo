#---------------------------------------------------------------------
# Makefile for Kangaroo
#
# Author : Jean-Luc PONS

.DEFAULT_GOAL := all

CXX        ?= g++
CUDA       ?= /usr/local/cuda-8.0
CXXCUDA    ?= /usr/bin/g++-4.8
NVCC       ?= $(CUDA)/bin/nvcc
TARGET     ?= kangaroo

# Use the compiler target so cross-compilers select the right CPU flags too.
ARCH       := $(firstword $(subst -, ,$(shell $(CXX) -dumpmachine)))
ifneq ($(filter x86_64 amd64,$(ARCH)),)
ARCHFLAGS  = -m64 -mssse3
else ifneq ($(filter aarch64 arm64,$(ARCH)),)
ARCHFLAGS  =
else
$(error Unsupported CPU architecture: $(ARCH). Use an x86-64 or ARM64 compiler)
endif

OBJDIR     = obj/$(ARCH)$(if $(gpu),-gpu,-cpu)$(if $(debug),-debug,-release)$(if $(filter 1,$(wide)),-wide,)

SRC = SECPK1/IntGroup.cpp main.cpp SECPK1/Random.cpp \
      Timer.cpp SECPK1/Int.cpp SECPK1/IntMod.cpp \
      SECPK1/Point.cpp SECPK1/SECP256K1.cpp \
      Kangaroo.cpp HashTable.cpp Thread.cpp Check.cpp \
      Backup.cpp Network.cpp Merge.cpp PartMerge.cpp Nikolaev.cpp NikolaevWalk.cpp

OBJET = $(addprefix $(OBJDIR)/,$(SRC:.cpp=.o))
TESTBIN = $(OBJDIR)/int_arithmetic_test
DISTTESTBIN = $(OBJDIR)/distance_test
GPUTESTBIN = $(OBJDIR)/gpu_layout_test
NIKTESTBIN = $(OBJDIR)/nikolaev_test
WILDBENCHBIN = $(OBJDIR)/wild_benchmark
DISTTESTOBJ = $(filter $(OBJDIR)/SECPK1/%.o $(OBJDIR)/Timer.o $(OBJDIR)/HashTable.o,$(OBJET))

ifeq ($(wide),1)
BUILD_CPPFLAGS += -DWIDE_DIST
endif

BUILD_CPPFLAGS += -I.
CXXFLAGS  += -std=c++11 -Wno-unused-result -Wno-write-strings
LFLAGS    += -lpthread

ifdef debug
CXXFLAGS  += -g
NVCCFLAGS += -G -g
else
CXXFLAGS  += -O2
NVCCFLAGS += -O2
endif

#--------------------------------------------------------------------

ifdef gpu
OBJET     += $(OBJDIR)/GPU/GPUEngine.o
BUILD_CPPFLAGS += -DWITHGPU -I$(CUDA)/include
LFLAGS    += -L$(CUDA)/lib64 -lcudart

$(OBJDIR)/GPU/GPUEngine.o: GPU/GPUEngine.cu GPU/GPUEngine.h GPU/GPUMath.h GPU/GPUDistance.h GPU/GPUCompute.h GPU/GPUNikolaev.h GPU/GPUNikolaev.cuh GPU/GPUNikolaevMath.h GPU/GPUNikolaevWalkMath.h GPU/GPUNikolaevState.h NikolaevWalk.h Nikolaev.h SECPK1/Int.h Constants.h
	@mkdir -p $(dir $@)
	$(NVCC) $(CPPFLAGS) $(BUILD_CPPFLAGS) $(NVCCFLAGS) -std=c++11 -maxrregcount=0 --ptxas-options=-v --compile --compiler-options -fPIC -ccbin $(CXXCUDA) -m64 -I$(CUDA)/include -gencode=arch=compute_$(ccap),code=sm_$(ccap) -o $@ -c $<
endif

$(OBJDIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(BUILD_CPPFLAGS) $(CXXFLAGS) $(ARCHFLAGS) -MMD -MP -o $@ -c $<

.PHONY: all bsgs test clean

all: bsgs

# Keep the original target name and relink when switching build configurations.
bsgs: $(OBJET)
	@echo Making Kangaroo...
	$(CXX) $(ARCHFLAGS) $(LDFLAGS) $(OBJET) $(LFLAGS) $(LDLIBS) -o $(TARGET)

$(TESTBIN): tests/int_arithmetic.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(BUILD_CPPFLAGS) $(CXXFLAGS) $(ARCHFLAGS) -MMD -MP -MF $@.d $(LDFLAGS) -o $@ $< $(LDLIBS)

$(DISTTESTBIN): tests/distance.cpp $(DISTTESTOBJ)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(BUILD_CPPFLAGS) $(CXXFLAGS) $(ARCHFLAGS) -MMD -MP -MF $@.d $(LDFLAGS) -o $@ $< $(DISTTESTOBJ) $(LFLAGS) $(LDLIBS)

$(GPUTESTBIN): tests/gpu_layout.cpp GPU/GPUDistance.h GPU/GPUEngine.h Constants.h
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(BUILD_CPPFLAGS) $(CXXFLAGS) $(ARCHFLAGS) -MMD -MP -MF $@.d $(LDFLAGS) -o $@ $< $(LDLIBS)

$(NIKTESTBIN): tests/nikolaev.cpp $(DISTTESTOBJ) $(OBJDIR)/NikolaevWalk.o
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(BUILD_CPPFLAGS) $(CXXFLAGS) $(ARCHFLAGS) -MMD -MP -MF $@.d $(LDFLAGS) -o $@ $< $(DISTTESTOBJ) $(OBJDIR)/NikolaevWalk.o $(LFLAGS) $(LDLIBS)

test: $(TESTBIN) $(DISTTESTBIN) $(GPUTESTBIN) $(NIKTESTBIN)
	./$(TESTBIN)
	./$(DISTTESTBIN)
	./$(GPUTESTBIN)
	./$(NIKTESTBIN)

$(WILDBENCHBIN): experiments/research/wild_benchmark.cpp $(DISTTESTOBJ) $(OBJDIR)/NikolaevWalk.o
	$(CXX) $(CPPFLAGS) $(BUILD_CPPFLAGS) $(CXXFLAGS) $(ARCHFLAGS) -MMD -MP -MF $@.d $(LDFLAGS) -o $@ $< $(DISTTESTOBJ) $(OBJDIR)/NikolaevWalk.o $(LFLAGS) $(LDLIBS)

.PHONY: wild-benchmark
wild-benchmark: $(WILDBENCHBIN)

clean:
	@echo Cleaning $(OBJDIR)...
	@rm -f $(OBJET) $(OBJET:.o=.d) $(TESTBIN) $(TESTBIN).d $(DISTTESTBIN) $(DISTTESTBIN).d $(GPUTESTBIN) $(GPUTESTBIN).d $(NIKTESTBIN) $(NIKTESTBIN).d $(WILDBENCHBIN) $(WILDBENCHBIN).d

-include $(OBJET:.o=.d) $(TESTBIN).d $(DISTTESTBIN).d $(GPUTESTBIN).d $(NIKTESTBIN).d $(WILDBENCHBIN).d
