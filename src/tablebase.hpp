#pragma once
#include <array>
#include <cstdint>
#include <vector>

#include "cube.hpp"


namespace tablebase {
constexpr int kBucketSize = 2;

// one tablebase entry: the packed state itself (two 64-bit words), so
// states decode directly from the entries and no hash ever has to be
// inverted
struct TBEntry {
    uint64_t lo;
    uint64_t hi;
};
using Tablebase = std::vector<std::array<TBEntry, kBucketSize>>;

extern std::vector<Tablebase> tablebase_depths;


void Init();
bool Contains(const State& state);
bool Contains(const State& state, int depth);
}
