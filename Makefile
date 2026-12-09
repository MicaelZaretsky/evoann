CC      ?= gcc
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifneq ($(filter x86_64 amd64,$(UNAME_M)),$(UNAME_M))
  $(error EvoANN requires an x86-64 CPU with AVX2+FMA+POPCNT (detected: $(UNAME_M)). ARM64 / Apple Silicon is not currently supported)
endif

CFLAGS  := -O3 -march=native -mavx2 -mfma -mpopcnt -Wall -Wextra -std=c11 -Isrc
CORE    := src/core_math.c src/quantizers.c src/rabitq4b_kernel.c

ifeq ($(UNAME_S),Darwin)
  SHLIB := libevoann.dylib
  SHFLAGS := -dynamiclib -fPIC
else
  SHLIB := libevoann.so
  SHFLAGS := -shared -fPIC
endif

.PHONY: all test clean

all: build/$(SHLIB) build/evoann_verify build/evoann_final_bench

build:
	mkdir -p build

build/$(SHLIB): $(CORE) src/evoann_dll.c | build
	$(CC) $(CFLAGS) $(SHFLAGS) $(CORE) src/evoann_dll.c -lm -o $@
	cp -f $@ python/evoann/$(SHLIB)

build/evoann_verify: $(CORE) src/verify.c | build
	$(CC) $(CFLAGS) $(CORE) src/verify.c -lm -o $@

build/evoann_final_bench: $(CORE) src/final_bench.c | build
	$(CC) $(CFLAGS) $(CORE) src/final_bench.c -lm -o $@

test: all
	./build/evoann_verify
	python3 tests/test_evoann.py

clean:
	rm -rf build python/evoann/$(SHLIB)
