#pragma once
#include "joint.hpp"
#include "rotation.hpp"


// the device twins of the joint.hpp search-side helpers (RowDecode /
// StateUpdate / FrameUpdate). The tables are addressed through flat
// __constant__ pointers instead of the host's std::array globals, which is
// why the logic is duplicated - EVERY change to the decode/update logic
// must be mirrored here and in joint.hpp (the pure arithmetic in joint.hpp
// - RotNewStdMap, CrossPairCfg, RecoverMod3's contract - is shared
// verbatim through CUBE_HOST_DEVICE).

namespace joint {

extern __constant__ uint32_t* d_corner_change;
extern __constant__ uint32_t* d_row_index;
extern __constant__ uint32_t* d_slot_image_flag;  // [slot*kNumSym + h]
extern __constant__ uint32_t* d_heuristic;        // [slot*kRowWords + word]
extern __constant__ uint16_t* d_edge_change;      // [(demo rot*kNumProbes + probe)*kPairCfg + cfg]
extern __constant__ uint16_t* d_edge_rel;         // [(sym*kNumHeurProbes + probe)*kPairCfg + cfg]
extern __constant__ uint8_t* d_sym_change;        // [sym*32 + change]
extern __constant__ uint8_t* d_rot_change;        // [sym*kNumRot + conj]


// the multiply-shift variant of the mod 3 recovery (only two mul.lo.s32; on
// the contract domain 0 <= prev <= 27, 0 <= mod3 <= 2 it is bit-identical to
// the host version - verified exhaustively in statistics/fastest_demo)
__device__ __forceinline__ uint8_t DRecoverMod3(uint8_t parent, uint8_t bits) {
    const unsigned x = unsigned(bits) + 28u - unsigned(parent);  // 1..30
    const unsigned q = (x * 11u) >> 5;                           // == x / 3
    return uint8_t(unsigned(bits) + 27u - 3u * q);              // == parent - 1 + x % 3
}


struct DRowEntry {
    uint8_t std_rot;
    uint8_t demo_rot;
    uint32_t slot;
    uint8_t sym;
    uint8_t conj;   // 17 (S') = the row terminator
};


// the device twin of joint::RowDecode
__device__ __forceinline__ DRowEntry DRowDecode(uint32_t base, uint8_t sym, uint32_t i) {
    DRowEntry ch;
    const uint32_t entry = d_corner_change[base + i];
    ch.conj = uint8_t(((entry >> 27) << 1) + (i & 1));
    ch.demo_rot = d_rot_change[(size_t(sym) * kNumRot) + ch.conj];
    ch.std_rot = RotNewStdMap(ch.demo_rot);
    ch.slot = entry & corner::kSlotIdMask;
    const uint8_t sc = d_sym_change[(size_t(sym) * 32) + ((entry >> 22) & 31u)];
    ch.sym = uint8_t(sc & 7u);
    if (sc > 7u) {  // stabilizer successor (~3%)
        ch.slot = d_slot_image_flag[(size_t(ch.slot) * corner::kNumSym) + (sc >> 3)];
    }
    return ch;
}


// the device twin of joint::StateUpdate: the corner part from the row entry
// plus the 6 pair transitions
__device__ __forceinline__ void DStateUpdate(const State& parent, const DRowEntry& entry,
                                             State& child) {
    child.corner_slot = entry.slot;
    child.corner_sym = entry.sym;
    const size_t ec_base = size_t(entry.demo_rot) * kNumProbes;
    #pragma unroll
    for (int j = 0; j < kNumProbes; j++) {
        child.pairs[j] = d_edge_change[(ec_base + j) * kPairCfg + parent.pairs[j]];
    }
}


// the device twin of joint::FrameUpdate (AFTER DStateUpdate, on the already
// built child state): 6 matching probe chains plus the 6 cross face pairs;
// returns false (partial frame, discarded) when a value reaches prune_bound
__device__ __forceinline__ bool DFrameUpdate(const State& child, const Frame& parent_frame,
                                             const DRowEntry& entry, Frame& child_frame,
                                             uint8_t prune_bound) {
    const size_t rel_base = size_t(entry.sym) * kNumHeurProbes;
    const uint32_t* hrow = d_heuristic + (size_t(entry.slot) * kRowWords);
    #pragma unroll
    for (int j = 0; j < kNumProbes; j++) {
        const uint16_t r = d_edge_rel[(rel_base + j) * kPairCfg + child.pairs[j]];
        const uint32_t bits = (hrow[r >> 4] >> ((r & 15) << 1)) & 3u;
        const uint8_t v = DRecoverMod3(parent_frame.value[j], uint8_t(bits));
        if (v >= prune_bound) {
            return false;
        }
        child_frame.value[j] = v;
    }
    #pragma unroll
    for (int t = 0; t < kNumCrossProbes; t++) {
        const uint16_t r = d_edge_rel[(rel_base + kNumProbes + t) * kPairCfg + CrossPairCfg(child, t)];
        const uint32_t bits = (hrow[r >> 4] >> ((r & 15) << 1)) & 3u;
        const uint8_t v = DRecoverMod3(parent_frame.value[kNumProbes + t], uint8_t(bits));
        if (v >= prune_bound) {
            return false;
        }
        child_frame.value[kNumProbes + t] = v;
    }
    return true;
}


// recovers the parent node (state + frame values) after the STANDARD
// rotation std_rot was made, for the walk backs (the resumable per-thread
// state has no node stack)
__device__ __forceinline__ void DRevertNode(State& state, Frame& frame, uint8_t std_rot) {
    const uint8_t rev = uint8_t(std_rot ^ 1);
    corner::DRotate(state.corner_slot, state.corner_sym, rev);
    const uint8_t rev_demo = RotNewStdMap(rev);
    const size_t ec_base = size_t(rev_demo) * kNumProbes;
    const size_t rel_base = size_t(state.corner_sym) * kNumHeurProbes;
    const uint32_t* hrow = d_heuristic + (size_t(state.corner_slot) * kRowWords);
    #pragma unroll
    for (int j = 0; j < kNumProbes; j++) {
        const uint16_t cfg = d_edge_change[(ec_base + j) * kPairCfg + state.pairs[j]];
        state.pairs[j] = cfg;
        const uint16_t r = d_edge_rel[(rel_base + j) * kPairCfg + cfg];
        const uint32_t bits = (hrow[r >> 4] >> ((r & 15) << 1)) & 3u;
        frame.value[j] = DRecoverMod3(frame.value[j], uint8_t(bits));
    }
    #pragma unroll
    for (int t = 0; t < kNumCrossProbes; t++) {
        const uint16_t cfg = CrossPairCfg(state, t);
        const uint16_t r = d_edge_rel[(rel_base + kNumProbes + t) * kPairCfg + cfg];
        const uint32_t bits = (hrow[r >> 4] >> ((r & 15) << 1)) & 3u;
        frame.value[kNumProbes + t] = DRecoverMod3(frame.value[kNumProbes + t], uint8_t(bits));
    }
}
}
