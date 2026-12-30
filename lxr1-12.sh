#!/bin/bash
#BSUB -J lxr1-12
#BSUB -n 20
#BSUB -x
#BSUB -W 0:30
#BSUB -o out.%J.out
#BSUB -e err.%J.err
#BSUB -m "polus-c3-ib polus-c4-ib"

BIND="close"
PLACES="cores"
export OMP_PROC_BIND=$BIND
export OMP_PLACES=$PLACES

g++ -O2 -std=c++11 -fopenmp openmplxr.cpp -o openmp

THREADS_LIST=(1 2 4 8 16) 

SIZES_LIST=("80 80")
for size in "${SIZES_LIST[@]}"; do
    M=$(echo $size | cut -d' ' -f1)
    N=$(echo $size | cut -d' ' -f2)
    
    echo ">>> M=$M, N=$N"
    
    for threads in "${THREADS_LIST[@]}"; do
        echo " M=$M, N=$N | 线程: $threads"
        echo "============================"
        
        export OMP_NUM_THREADS=$threads
        
        echo "$M $N $threads" | ./openmp  
        
        echo ""
    done
done
