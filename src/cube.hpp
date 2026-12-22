#pragma once
#include <compare>
#include <cstdint>
#include <utility>


// the free functions in this header are pure arithmetic and shared
// verbatim with the device code (no duplicated D-variants to keep in sync)
#ifdef __CUDACC__
#define CUBE_HOST_DEVICE __host__ __device__
#else
#define CUBE_HOST_DEVICE
#endif


// the tracked edge pairs are part of the state definition, so their model
// constants live here: the 6 probes form a fixed perfect matching over the
// 12 edges and together determine the full edge permutation + orientation
constexpr int kNumProbes = 6;
constexpr uint32_t kPairCfg = 528;    // (12 slots x 2 markers) x (11 slots x 2)

// the fixed 3+3 perfect matching covering all 12 edges (probe j tracks the
// pair kProbes[j])
constexpr std::pair<uint8_t, uint8_t> kProbes[kNumProbes] = {
    {0, 8}, {1, 2}, {3, 11}, {4, 5}, {6, 7}, {9, 10},
};


// packs a pair cfg from (slot, marker index) of both tracked edges - the
// piece level model (s2 != s1; the second slot is indexed over the 11
// remaining slots, the marker over the slot's 2 orientation vectors)
CUBE_HOST_DEVICE constexpr uint16_t PackPair(int s1, int o1, int s2, int o2) {
    return uint16_t((((s1 * 2 + o1) * 11 + (s2 - int(s2 > s1))) * 2 + o2));
}


// the search state: the reduced corner state plus the raw cfgs of the 6
// tracked edge pairs (~120 bits, no tight packing - the pairs carry more
// information than the 12!*2^11 edge positions they encode). The joint
// heuristic values are NOT part of the state: they are derived data (a
// pure function of the state) carried alongside it in a joint::Frame.
struct State {
    uint32_t corner_slot;        // < 1922856 (21 bits used)
    uint8_t corner_sym;          // < 6 (3 bits used, the witness symmetry)
    uint16_t pairs[kNumProbes];  // < kPairCfg each (the raw probe cfgs)
    std::strong_ordering operator<=>(const State&) const = default;
};


constexpr uint32_t kNonLegalSlot = 0xFFFFFFFFu;

constexpr State kSolvedState = [] {
    State state{};
    for (int j = 0; j < kNumProbes; j++) {
        state.pairs[j] = PackPair(kProbes[j].first, 0, kProbes[j].second, 0);
    }
    return state;
}();

constexpr State kNonLegalState = [] {
    State state{};
    state.corner_slot = kNonLegalSlot;
    state.corner_sym = uint8_t(0xFF);
    for (uint16_t& pair : state.pairs) {
        pair = 0xFFFF;
    }
    return state;
}();


// the CUBE_HOST_DEVICE macro at the top of this header marks the free
// arithmetic functions below as shared host/device code


// unpacks a pair cfg back into (slot, marker index) of both tracked edges
// (the inverse of PackPair) - used to assemble cross pair cfgs from the
// tracked matching cfgs
CUBE_HOST_DEVICE inline void UnpackPair(uint16_t cfg, int& s1, int& o1,
                                        int& s2, int& o2) {
    const int v = int(cfg) >> 1;  // (s1*2+o1)*11 + (s2 - (s2 > s1))
    const int a = v / 11;         // s1*2 + o1
    const int b = v - a * 11;     // s2 - (s2 > s1)
    s1 = a >> 1;
    o1 = a & 1;
    s2 = b + int(b >= s1);
    o2 = int(cfg) & 1;
}


// ==================== the packed state ====================
// The tt/tb entries store the state as two 64-bit words. The low word uses
// 56 bits (slot 21 | sym 3 | pairs[0] 16 | pairs[1] 16) and has 8 spare
// bits at the top where the transposition table rides its doubled depth;
// no real state ever has bits 50..55 set (pairs[1] < 528).

CUBE_HOST_DEVICE inline uint64_t PackStateLow(const State& state) {
    return uint64_t(state.corner_slot) | (uint64_t(state.corner_sym) << 21) |
           (uint64_t(state.pairs[0]) << 24) | (uint64_t(state.pairs[1]) << 40);
}

CUBE_HOST_DEVICE inline uint64_t PackStateHigh(const State& state) {
    return uint64_t(state.pairs[2]) | (uint64_t(state.pairs[3]) << 16) |
           (uint64_t(state.pairs[4]) << 32) | (uint64_t(state.pairs[5]) << 48);
}

CUBE_HOST_DEVICE inline State UnpackState(uint64_t lo, uint64_t hi) {
    State state;
    state.corner_slot = uint32_t(lo & 0x1FFFFFULL);
    state.corner_sym = uint8_t((lo >> 21) & 7);
    state.pairs[0] = uint16_t((lo >> 24) & 0xFFFF);
    state.pairs[1] = uint16_t((lo >> 40) & 0xFFFF);
    state.pairs[2] = uint16_t(hi & 0xFFFF);
    state.pairs[3] = uint16_t((hi >> 16) & 0xFFFF);
    state.pairs[4] = uint16_t((hi >> 32) & 0xFFFF);
    state.pairs[5] = uint16_t((hi >> 48) & 0xFFFF);
    return state;
}


// ==================== the state hashes ====================
// Two independent NON-REVERSIBLE hashes over the packed words. The tt/tb
// store the packed state itself and compare it in full, so no hash ever
// has to be inverted and the identity is exact regardless of table size.

// David Stafford Mix13 (the SplitMix64 finalizer)
CUBE_HOST_DEVICE inline uint64_t Mix64(uint64_t num) {
    num ^= num >> 30;               // NOLINT
    num *= 0xbf58476d1ce4e5b9ULL;   // NOLINT
    num ^= num >> 27;               // NOLINT
    num *= 0x94d049bb133111ebULL;   // NOLINT
    num ^= num >> 31;               // NOLINT
    return num;
}

CUBE_HOST_DEVICE inline uint64_t StateHash1(uint64_t lo, uint64_t hi) {
    return Mix64(lo ^ Mix64(hi));
}

CUBE_HOST_DEVICE inline uint64_t StateHash2(uint64_t lo, uint64_t hi) {
    return Mix64(hi ^ Mix64(lo ^ 0x5555555555555555ULL));
}
