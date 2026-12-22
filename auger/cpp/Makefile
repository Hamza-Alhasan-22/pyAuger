# Makefile for the standalone C++ Auger calculators.
#
# On NERSC Perlmutter:
#   module load gcc   # (or PrgEnv-gnu)
#   make
#
# On a generic Linux box with g++:
#   make
#
# On Windows with g++ (MinGW-w64):
#   mingw32-make
#
# To override compiler:
#   make CXX=icpx

# make has its own default for CXX, which can be wrong on Windows, so "?=" is not enough
ifeq ($(origin CXX),default)
CXX      = g++
endif
CXXFLAGS ?= -O3 -std=c++17 -fopenmp -Wall -Wextra
LDFLAGS  ?= -fopenmp

# Windows: the programs end in .exe and include the g++ runtime
ifeq ($(OS),Windows_NT)
EXE    = .exe
STATIC = -static-libgcc -static-libstdc++
endif

TARGETS = matrix_element_calc$(EXE) pair_generation_calc$(EXE)

.PHONY: all clean

all: $(TARGETS)

matrix_element_calc$(EXE): matrix_element_calc.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS) $(STATIC)

pair_generation_calc$(EXE): pair_generation_calc.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(STATIC)

clean:
	rm -f $(TARGETS) || del /Q $(TARGETS)