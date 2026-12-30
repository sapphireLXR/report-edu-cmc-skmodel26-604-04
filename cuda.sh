#!/bin/bash
#BSUB -J cuda
#BSUB -n 2
#BSUB -W 0:30
#BSUB -o out.%J.out
#BSUB -e err.%J.err
#BSUB -q normal
#BSUB -m "polus-c3-ib polus-c4-ib"
#BSUB -R "span[hosts=1]"
#BSUB -gpu "num=2:mode=exclusive_process"

source /polusfs/setenv/setup.OpenMPI

make ARCH=sm_60 HOST_COMP=mpicc || exit 1

mpirun -np 2 ./cudalxr 12000 18000 --max-iter 2000 --metrics-only --output large_gpu2_same
