# XPv4 QUBO 32Q verification

**Independent check of the 32-qubit QUBO ground state.** The branch-and-bound
result is compared against a different code path: for each of the 4096 outer
spin states, an exhaustive scan of all 2^20 inner states (no pruning), over the
full 2^32 = 4,294,967,296 configurations.

This closes the gap where the 30Q/32Q results had no reference beyond the
solver's own bounds (only the 24Q case had been checked against brute force).

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

N_inner = 2^20, 4096 outer states, 40 inner edges, 32 cross edges, 24 outer edges:

| path | 24Q (0.017B) | 30Q (1.074B) | 32Q (4.295B) |
|---|---:|---:|---:|
| branch-and-bound E_min | -23.52553 | -32.74429 | -36.13164 |
| full scan E_min | -23.52553 | -32.74429 | -36.13164 |
| verdict | MATCH | MATCH | MATCH |
| B&B time | 3.3 ms | 65.4 ms | 56.1 ms |
| full-scan time | 254 ms | 12.5 s | 67.4 s |

`exit 0` when every size matches. The 24Q row also agrees with the original
24-qubit brute force (0x5423c).

The winning state index differs at 24Q (`0x5423c` vs `0x35423d`) because the
ground state is degenerate: several configurations share the same minimal
energy, so both are correct. At 30Q and 32Q the indices coincide.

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
