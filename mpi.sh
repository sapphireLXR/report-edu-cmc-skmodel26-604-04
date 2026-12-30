#!/bin/bash
#BSUB -J mpi
#BSUB -n 20
#BSUB -W 0:30
#BSUB -o out.%J.out
#BSUB -e err.%J.err
#BSUB -q normal
#BSUB -m "polus-c3-ib polus-c4-ib"

source /polusfs/setenv/setup.OpenMPI

mpicxx -O2 -std=c++11 mpilxr.cpp -o mpilxr

PROCS_LIST=(1 2 4 8 16)
SIZES_LIST=("400 600" "800 1200")

for size in "${SIZES_LIST[@]}"; do
    M=$(echo $size | cut -d' ' -f1)
    N=$(echo $size | cut -d' ' -f2)
    
    for np in "${PROCS_LIST[@]}"; do
        echo ">>> 正在运行 MPI: 进程数 = $np, 网格 = ($M, $N)"
        
        mpirun -np $np ./mpilxr $M $N
        echo ""
    done
done
