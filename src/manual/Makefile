CXX      ?= g++
MPICXX   ?= mpicxx
CXXFLAGS  = -O3 -std=c++17
UTILS     = ../utils/matrix.h ../utils/file.h ../utils/timer.h

all: manual_openmp manual_mpi manual_hybrid

manual_openmp: openMP.cpp $(UTILS)
	$(CXX) $(CXXFLAGS) -fopenmp openMP.cpp -o $@

manual_mpi: MPI.cpp $(UTILS)
	$(MPICXX) $(CXXFLAGS) MPI.cpp -o $@

manual_hybrid: Hybrid.cpp $(UTILS)
	$(MPICXX) $(CXXFLAGS) -fopenmp Hybrid.cpp -o $@

clean:
	rm -f manual_openmp manual_mpi manual_hybrid