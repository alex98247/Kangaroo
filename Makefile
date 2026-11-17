#---------------------------------------------------------------------
# Makefile for Kangaroo
#
# Author : Jean-Luc PONS

.DEFAULT_GOAL := all

CXX        ?= g++
CUDA       ?= /usr/local/cuda-8.0
CXXCUDA    ?= /usr/bin/g++-4.8
NVCC       ?= $(CUDA)/bin/nvcc

# Use the compiler target so cross-compilers select the right CPU flags too.
ARCH       := $(firstword $(subst -, ,$(shell $(CXX) -dumpmachine)))
ifneq ($(filter x86_64 amd64,$(ARCH)),)
ARCHFLAGS  = -m64 -mssse3
else ifneq ($(filter aarch64 arm64,$(ARCH)),)
ARCHFLAGS  =
else
$(error Unsupported CPU architecture: $(ARCH). Use an x86-64 or ARM64 compiler)
endif

OBJDIR     = obj/$(ARCH)$(if $(gpu),-gpu,-cpu)$(if $(debug),-debug,-release)

SRC = SECPK1/IntGroup.cpp main.cpp SECPK1/Random.cpp \
      Timer.cpp SECPK1/Int.cpp SECPK1/IntMod.cpp \
      SECPK1/Point.cpp SECPK1/SECP256K1.cpp \
      Kangaroo.cpp HashTable.cpp Thread.cpp Check.cpp \
      Backup.cpp Network.cpp Merge.cpp PartMerge.cpp

OBJET = $(addprefix $(OBJDIR)/,$(SRC:.cpp=.o))
TESTBIN = $(OBJDIR)/int_arithmetic_test

CPPFLAGS  += -I.
CXXFLAGS  += -Wno-unused-result -Wno-write-strings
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
CPPFLAGS  += -DWITHGPU -I$(CUDA)/include
LFLAGS    += -L$(CUDA)/lib64 -lcudart

$(OBJDIR)/GPU/GPUEngine.o: GPU/GPUEngine.cu GPU/GPUEngine.h GPU/GPUMath.h GPU/GPUCompute.h SECPK1/Int.h Constants.h
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -maxrregcount=0 --ptxas-options=-v --compile --compiler-options -fPIC -ccbin $(CXXCUDA) -m64 -I$(CUDA)/include -gencode=arch=compute_$(ccap),code=sm_$(ccap) -o $@ -c $<
endif

$(OBJDIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCHFLAGS) -MMD -MP -o $@ -c $<

.PHONY: all bsgs test clean

all: bsgs

# Keep the original target name and relink when switching build configurations.
bsgs: $(OBJET)
	@echo Making Kangaroo...
	$(CXX) $(ARCHFLAGS) $(LDFLAGS) $(OBJET) $(LFLAGS) $(LDLIBS) -o kangaroo

$(TESTBIN): tests/int_arithmetic.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCHFLAGS) -MMD -MP -MF $@.d $(LDFLAGS) -o $@ $< $(LDLIBS)

test: $(TESTBIN)
	./$(TESTBIN)

clean:
	@echo Cleaning $(OBJDIR)...
	@rm -f $(OBJET) $(OBJET:.o=.d) $(TESTBIN) $(TESTBIN).d

-include $(OBJET:.o=.d) $(TESTBIN).d
