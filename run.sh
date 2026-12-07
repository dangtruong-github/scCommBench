#!/bin/bash

source /opt/intel/oneapi/setvars.sh
make && {
    mpirun -np 1 ./main -r data/hgdp.qc.pruned --n-iter 1000 -o data/hgdp.qc.pruned/test_new.bin > out.log 2> err.log
}