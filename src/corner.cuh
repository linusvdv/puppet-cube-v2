#pragma once
#include "corner.hpp"
#include "rotation.hpp"


namespace corner {
extern __constant__ uint32_t* d_slot_move;
extern __constant__ uint32_t* d_slot_image;
extern __constant__ uint64_t* d_word;
extern __constant__ uint8_t* d_conj_rot;    // [sym*kNumRot + rot]
extern __constant__ uint8_t* d_sym_change;  // [change*kNumSym + sym]


// 3 lookups: the tiny tables live in constant memory; d_slot_image fires
// only for stabilizer-class successors (~3% of transitions)
__device__ inline bool DRotate(uint32_t& slot, uint8_t& sym, uint8_t rot) {
    rot = d_conj_rot[(size_t(sym)*kNumRot)+rot];
    const uint32_t packed = d_slot_move[(size_t(slot)*kNumRot)+rot];
    if (packed == kIllegalMove) {
        return false;
    }
    const uint32_t next = packed & kSlotIdMask;
    const uint8_t sh = d_sym_change[(size_t((packed >> 22) & 31)*kNumSym)+sym];
    sym = uint8_t(sh & 7);
    const uint8_t h = uint8_t(sh >> 3);
    slot = h != 0 ? d_slot_image[(size_t(next)*kNumSym)+h] : next;
    return true;
}


__device__ inline uint64_t DGetHeuristic(uint32_t slot, uint8_t sym) {
    return d_word[(size_t(slot)*kNumSym)+sym];
}
}
