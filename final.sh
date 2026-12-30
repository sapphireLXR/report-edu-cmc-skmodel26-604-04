#!/bin/bash
#BSUB -J finallxr
#BSUB -n 4
#BSUB -W 0:30
#BSUB -o out.%J.out
#BSUB -e err.%J.err
#BSUB -q normal
#BSUB -m "polus-c3-ib polus-c4-ib"
#BSUB -R "span[ptile=2] affinity[core(8)]"

source /polusfs/setenv/setup.OpenMPI

mpicxx -O2 -std=c++11 -fopenmp finallxr.cpp -o finallxr || exit 1

export OMP_NUM_THREADS=8

mpirun -np 4 ./finallxr 800 1200 8
