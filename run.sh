#!/bin/bash

source /opt/intel/oneapi/setvars.sh
make && {
    mpirun -np 6 ./main -m split_m -r data/hgdp.qc.pruned -n 1000 -o data/hgdp.qc.pruned/test_split_m.bin > out.log 2> err.log
    mpirun -np 1 ./main -m naive_seq -r data/hgdp.qc.pruned -n 1000 -o data/hgdp.qc.pruned/test_naive_seq.bin > out2.log 2> err2.log
    mpirun -np 6 ./main -m split_n -r data/hgdp.qc.pruned -n 1000 -o data/hgdp.qc.pruned/test_split_n.bin > out3.log 2> err3.log
}