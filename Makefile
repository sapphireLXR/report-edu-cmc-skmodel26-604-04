ARCH ?= sm_60
HOST_COMP ?= mpicc

all: cudalxr

cudalxr: cudalxr.cu
	nvcc -O3 -std=c++11 --fmad=false -DOMPI_SKIP_MPICXX -arch=$(ARCH) -ccbin=$(HOST_COMP) cudalxr.cu -o cudalxr -lstdc++ -lm

clean:
	rm -f cudalxr
