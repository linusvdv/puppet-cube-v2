#pragma once
#include "rotation.hpp"
#include "edge.hpp"


namespace edge {
extern __constant__ uint8_t* d_rotation_change;
extern __constant__ uint64_t* d_position_change;
extern __constant__ uint16_t* d_symmetry_change;
extern __constant__ uint16_t* d_orientation_change;

__device__ inline void DRotate(uint32_t& pos, uint8_t& sym, uint16_t& orient, uint8_t rot) {
    // change rotation relative to symmetry
    rot = d_rotation_change[(size_t(sym)*kNumRot)+rot];
    // position lookup (pos + symmetry change)
    uint64_t packed = d_position_change[(size_t(pos)*kNumRot)+rot];
    uint32_t sym_change = packed >> kPosShift;
    pos = packed & kPosMask;
    // change symmetry
    uint16_t packed_sym = d_symmetry_change[(size_t(sym_change)*kNumSym)+sym];
    uint8_t rel_sym = uint8_t(packed_sym>>8); // NOLINT
    sym = uint8_t(packed_sym);
    // orientation lookup
    orient = d_orientation_change[(((size_t(orient)*kNumSym)+rel_sym)*kNumRot)+rot]; // this rotation is not correct
}

}
