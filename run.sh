#!/usr/bin/env bash
set -e
cd /mnt/c/Users/Yuri/Documents/xeno-repos/xpv4-qubo-verify
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_qubo_verify.c -o /tmp/qubo_v -lm
OMP_NUM_THREADS=2 /tmp/qubo_v; echo "exit=$?"
