CC      ?= gcc
CFLAGS  ?= -O3 -march=native -ffp-contract=off -fopenmp
LDLIBS  ?= -lm

xp_qubo_verify: xp_qubo_verify.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

.PHONY: run clean

run: xp_qubo_verify
	./xp_qubo_verify

clean:
	rm -f xp_qubo_verify xp_qubo_verify.exe
