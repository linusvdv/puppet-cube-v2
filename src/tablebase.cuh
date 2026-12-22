#pragma once
#include "cube.hpp"
#include "tablebase.hpp"


namespace tablebase {
// the device tablebase: the same packed 16-byte entries as on the host
// ([half][bucket][slot])
extern __constant__ TBEntry* d_tablebase;
extern __constant__ uint64_t d_tablebase_size;

__device__ inline bool DContains(const State& state) {
    const uint64_t lo = PackStateLow(state);
    const uint64_t hi = PackStateHigh(state);
    uint64_t idx1 = StateHash1(lo, hi) % d_tablebase_size;
    for (int j = 0; j < kBucketSize; j++) {
        TBEntry save_value = d_tablebase[idx1*kBucketSize + j];
        if (save_value.lo == lo && save_value.hi == hi) { // already in tablebase
            return true;
        }
        if (save_value.lo == ~uint64_t(0)) { // empty
            return false;
        }
    }
    uint64_t idx2 = StateHash2(lo, hi) % d_tablebase_size;
    for (int j = 0; j < kBucketSize; j++) {
        TBEntry save_value = d_tablebase[(idx2+d_tablebase_size)*kBucketSize + j];
        if (save_value.lo == lo && save_value.hi == hi) { // already in tablebase
            return true;
        }
        if (save_value.lo == ~uint64_t(0)) { // empty
            return false;
        }
    }
    return false;
}
}
