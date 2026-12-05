# XPv4 QUBO 32Q / 36Q / 40Q verification

**Independent check of the QUBO ground state.** Up to 32 qubits the
branch-and-bound result is compared against a different code path: for each
outer spin state, an exhaustive scan of all 2^20 inner states (no pruning),
over the full 2^32 = 4,294,967,296 configurations.

At 36 and 40 qubits the exhaustive full scan is too slow (2^36 and 2^40
states), so the check is an optimality certificate: every outer state is
considered, the provable Holder bound |<q,k>| <= |q|_1 (spin keys are exactly
+-1) discards those that cannot beat the claimed optimum, and the rest get the
same exact FP32 full inner scan. That proves the reported energy is the global
minimum without trusting the int8 pruning bounds.

This closes the gap where the 30Q/32Q results had no reference beyond the
solver's own bounds (only the 24Q case had been checked against brute force).

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

N_inner = 2^20, 40 inner edges; the 24Q/30Q/32Q/36Q cases use the 32/24-edge
prefix (bit-identical to earlier runs), the 40Q case adds 16 cross and 16 outer
edges over outer qubits 12..19:

| path | 24Q (0.017B) | 30Q (1.074B) | 32Q (4.295B) | 36Q (68.7B) | 40Q (1.1T) |
|---|---:|---:|---:|---:|---:|
| branch-and-bound E_min | -23.52553 | -32.74429 | -36.13164 | -41.81063 | -47.52009 |
| reference E_min | -23.52553 | -32.74429 | -36.13164 | certificate | certificate |
| verdict | MATCH | MATCH | MATCH | PROVEN OPTIMAL | PROVEN OPTIMAL |
| B&B time | 3-17 ms | 65-73 ms | 56-446 ms | 1.8-2.5 s | 16.6 s |
| reference time | 254-266 ms | 12.5-16.2 s | 67-80 s | 36-55 s | 153 s |
| outer states scanned | n/a | n/a | n/a | 3,076/65,536 | 8,481/1,048,576 |

`exit 0` when every size matches. The 24Q row also agrees with the original
24-qubit brute force (0x5423c). The 36Q/40Q certificates prove optimality: the
energies agree to 1e-4 and only the outer states listed were scanned exactly,
the rest being excluded by the exact Holder bound.

The winning state index can differ between the two paths because the ground
state is degenerate: several configurations share the same minimal energy and
both are correct (e.g. 32Q printed `0xd181c21c` from B&B and `0xb135423d` from
the full scan in one run). The energies always agree.

The default run stops at 36Q; `QUBO_40=1 ./xp_qubo_verify` adds the 40Q case
(16x more outer states).

The author's 8-core run reported 10.994 ms for the 32Q branch-and-bound; here it
is 56 ms, still over 1000x faster than the full scan.

## Bug found on porting

`XPv4ChunkQ` is 200 bytes, so odd chunks are only 8-byte aligned while the
shared `_mm256_load_si256` helper requires 32; it segfaulted. Fixed by aligning
the struct to 64 bytes. The same class of bug was found in the Plato port.

## Honest limits

- The leaf energy is already exact FP32: spin keys are exactly `{-1,+1}`, so
  `k_i8` is exact and `exact_dot_f32_i8_64` is a plain FP32 dot product. Only the
  *pruning* bounds use the int8 `q_i16`. So the full scan is an external FP32
  reference for the energies; what it shares with the solver is the search
  structure, not a lossy key representation.
- 62 s is the cost of certainty here; the point is the comparison, not speed.
- One random Hamiltonian instance; there is no statistical claim across many.

## Build and run

Linux or WSL (POSIX, AVX2 + FMA):

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_qubo_verify.c -o xp_qubo_verify -lm
./xp_qubo_verify
```

## License

MIT.
