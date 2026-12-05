# XPv4 QUBO 32Q verification

**Independent check of the 32-qubit QUBO ground state.** The branch-and-bound
result is compared against a different code path: for each of the 4096 outer
spin states, an exhaustive scan of all 2^20 inner states (no pruning), over the
full 2^32 = 4,294,967,296 configurations.

This closes the gap where the 30Q/32Q results had no reference beyond the
solver's own bounds (only the 24Q case had been checked against brute force).

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

N_inner = 2^20, 4096 outer states, 40 inner edges, 32 cross edges, 24 outer edges:

| path | E_min | time |
|---|---:|---:|
| branch-and-bound | **-36.13164** | 66.9 ms |
| full scan (no pruning) | **-36.13164** | 62,191.8 ms (~62 s) |

`VERDICT: BRANCH-AND-BOUND == FULL SCAN (|dE| = 0.000e+00)`, exit 0.

The winning state index differs (`0xd181c21c` vs `0xb135423d`) because the
ground state is degenerate: several configurations share the same minimal
energy, so both are correct. The author's 8-core run reported 10.994 ms for the
branch-and-bound; here it is 66.9 ms, still ~930x faster than the full scan.

## Bug found on porting

`XPv4ChunkQ` is 200 bytes, so odd chunks are only 8-byte aligned while the
shared `_mm256_load_si256` helper requires 32; it segfaulted. Fixed by aligning
the struct to 64 bytes. The same class of bug was found in the Plato port.

## Honest limits

- The full scan uses the same int8 `K_all` and the same FP32 `exact_dot` as the
  solver's leaf evaluation, so it verifies the *search* (branch-and-bound) is
  exact, not the int8 quantisation against a FP32 ground truth.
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
