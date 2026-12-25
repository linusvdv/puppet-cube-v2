#pragma once

#include <cstdint>

#include "cube.hpp"

namespace edgecov {

// N = 12! * 2^12 / 4 = 490,497,638,400: the edge states for one fixed
// corner state X. The dropped factor of 4 is the last edge orientation
// (the marker sum over all 12 edges is even) and the edge permutation
// parity (equal to the corner permutation parity of X).
constexpr uint64_t kEdgeStates = 479001600ULL * 1024ULL;

// the default corner state X: among the 33 origin depth-31 positions of
// the -m 27 marathon (analysis/results/depth31.log_depth31_neighbors.json)
// four corner slots appear 3x (the mode - no single slot outweighs the
// others); the default is the smallest of them with sym 0 (all syms of a
// slot are equivalent for the statistics). Override with --x_slot/--x_sym.
constexpr uint32_t kDefaultXSlot = 1922819;
constexpr uint8_t kDefaultXSym = 0;

// the multiplicative index permutation (--permute_index): 15485863 is
// prime and coprime with kEdgeStates (2^20 * 3^5 * 5^2 * 7 * 11), so
// idx' = idx * mul % N is a bijection of the index range
constexpr uint64_t kIndexPermuteMul = 15485863;

constexpr int kNumEdges = 12;


CUBE_HOST_DEVICE inline uint32_t PopCount32(uint32_t x) {
#ifdef __CUDA_ARCH__
    return __popc(x);
#else
    return uint32_t(__builtin_popcount(x));
#endif
}


// e[piece] = 2*slot + marker (the solver's piece level edge model,
// markers over the slot's 2 orientation vectors); returns the dense edge
// state id in [0, kEdgeStates): the Lehmer rank of the piece->slot
// permutation with the parity-pairing bit dropped (r>>1) times 2^11 (the
// 12th marker is implied by the even marker sum). Consecutive Lehmer
// ranks r = 2q, 2q+1 differ only in the second to last digit, so they
// always encode opposite parity permutations - r>>1 is injective on the
// reachable (fixed parity) half. parity_out receives the permutation
// parity (the Lehmer digit sum mod 2, NOT r & 1).
CUBE_HOST_DEVICE inline uint64_t EncodeEdges(const uint8_t e[12],
                                             uint32_t* parity_out = nullptr) {
    uint64_t r = 0;
    uint32_t used = 0;
    uint32_t ori = 0;
    uint32_t digits = 0;
    for (int i = 0; i < 12; i++) {
        const uint32_t p = e[i] >> 1;
        const uint32_t d = p - PopCount32(used & ((1u << p) - 1));
        r = r * uint64_t(12 - i) + d;
        digits += d;
        used |= 1u << p;
        if (i < 11) {
            ori |= (e[i] & 1u) << i;
        }
    }
    if (parity_out != nullptr) {
        *parity_out = digits & 1;
    }
    return (r >> 1) << 11 | ori;
}


// the per walk rng stream: a SplitMix64 generator, a pure function of
// (seed, walk index) - the same walk index produces the same walk on any
// thread count / gpu / scheduling
struct WalkRng {
    uint64_t state = 0;

    CUBE_HOST_DEVICE void Init(uint64_t seed, uint64_t walk_idx) {
        state = Mix64(seed ^ Mix64(walk_idx + 0x9E3779B97F4A7C15ULL));
    }

    CUBE_HOST_DEVICE uint64_t Next() {
        state += 0x9E3779B97F4A7C15ULL;
        return Mix64(state);
    }
};

}  // namespace edgecov
