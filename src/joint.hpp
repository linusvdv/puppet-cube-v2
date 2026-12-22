#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include "corner.hpp"
#include "cube.hpp"
#include "utils.hpp"


namespace joint {

constexpr int kNumSlices = 12;        // the face-pair joint tables
constexpr uint32_t kRowWords = 396;   // kNumSlices * kPairCfg 2-bit values / 16
constexpr uint32_t kRowArea = uint32_t(corner::kNumSlots) * 16 + 2;  // the row area

// the demo rotation order (legality is closed under the 9 opposite-face
// pairs, so a 4-bit pair field + the row parity encode the rotation):
// pairs (R,L),(R',L'),(U,D),(U',D'),(F,B),(F',B'),(M,M'),(E,E'),(S,S').
// Plain C arrays (not std::array) so the device code can index them; the
// permutation is an involution, so both directions have the same values.
constexpr uint8_t kRotNewToStd[18] = {
    0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 13, 14, 15, 16, 17,
};
constexpr uint8_t kRotStdToNew[18] = {
    0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 13, 14, 15, 16, 17,
};


// the joint heuristic values of a state, carried alongside it through the
// search. The tables store the distances mod 3 only (2.84 GiB instead of
// 12 GB), so an exact value can only be recovered from the parent's exact
// value - the values are a pure function of the state (which is why they
// never have to enter the transposition table: two paths reaching the same
// state have the same values), carried for speed.
struct Frame {
    uint8_t value[kNumProbes];
};


void Init();

// the search heuristic: the max over the 6 per-probe values (admissible and
// consistent; dominates the corner heuristic pointwise)
inline uint8_t MaxHeuristic(const Frame& frame) {
    uint8_t h = 0;
    for (int j = 0; j < kNumProbes; j++) {
        h = std::max(h, frame.value[j]);
    }
    return h;
}


// the tables (mirrored to the device; all slot ids are MODULE slots - the
// corner module's BFS discovery order - and row_index absorbs the row
// layout's slot renumbering):
//   corner_change[row_index[slot] + i]: the legal rotations only (mean
//     12.19 of 18), pairs ascending, S' last (the terminator). Entry:
//       bits  0..20  the successor's module slot
//       bits 22..26  the symmetry change id
//       bits 27..30  the rotation pair (the row parity picks within)
//   slot_image_flag[slot][h]: the stabilizer-corrected module slot (read
//     only when h != 0, ~3% of transitions)
//   heuristic[slot][396 words]: the 12 face-pair slices' distances mod 3,
//     2 bits each (2.84 GiB)
//   edge_change[rot*6 + probe][cfg]: the pair transition, demo rotation order
//   edge_rel[sym*6 + probe][cfg]: the fused slice selector + pair
//     canonicalization -> the flat 2-bit index into the successor's row
//   sym_change[sym*32 + change]: new sym | h << 3
//   rot_change[sym*18 + conj rot]: the real rotation (demo order)
extern std::vector<uint32_t> corner_change;
extern std::vector<uint32_t> row_index;
extern std::vector<std::array<uint32_t, corner::kNumSym>> slot_image_flag;
extern std::vector<std::array<uint32_t, kRowWords>> heuristic;
extern std::vector<std::array<std::array<uint16_t, kPairCfg>, kNumProbes>> edge_change;  // [demo rot][probe]
extern std::vector<std::array<std::array<uint16_t, kPairCfg>, kNumProbes>> edge_rel;     // [sym][probe]
extern std::vector<std::array<uint8_t, 32>> sym_change;          // [sym][change]
extern std::vector<std::array<uint8_t, 18>> rot_change;          // [sym][conj rot]
extern std::array<uint16_t, kNumProbes> probe_home;


// it is guaranteed that 0 <= prev <= 27, 0 <= mod3 <= 2 and the true value
// lies in {prev-1, prev, prev+1}; {prev-1, prev, prev+1} hit three distinct
// residues, so the residue pins the value
inline uint8_t RecoverMod3(uint8_t prev, uint8_t mod3) {
    return prev - 1 + ((mod3 + 28u - prev) % 3u);
}


// ==================== the search-side helpers ====================

// one decoded row entry. `conj` is the class-frame demo rotation; the row is
// the legal rotations only, pairs ascending, so S' (conj == 17) is always
// the last entry - the searches' iteration terminator.
struct RowEntry {
    uint8_t std_rot;   // the real rotation, standard order
    uint8_t demo_rot;  // the real rotation, demo order (the edge_change index)
    uint32_t slot;     // the successor's module slot
    uint8_t sym;       // the successor's witness symmetry
    uint8_t conj;      // the class-frame demo rotation; 17 (S') = terminator
};


// decodes row entry i of the row of (slot, sym) - i counts over the LEGAL
// rotations (0..n_legal-1, ascending demo pairs). base = row_index[slot].
inline RowEntry RowDecode(uint32_t base, uint8_t sym, uint32_t i) {
    RowEntry ch;
    const uint32_t entry = corner_change[base + i];
    ch.conj = uint8_t(((entry >> 27) << 1) + (i & 1));
    ch.demo_rot = rot_change[sym][ch.conj];
    ch.std_rot = kRotNewToStd[ch.demo_rot];
    ch.slot = entry & 0x1FFFFFu;
    const uint8_t sc = sym_change[sym][(entry >> 22) & 31];
    ch.sym = uint8_t(sc & 7);
    if (sc > 7) {  // stabilizer successor (~3%)
        ch.slot = slot_image_flag[ch.slot][sc >> 3];
    }
    return ch;
}


// the state half of the child update: the corner part from the row entry
// plus the 6 pair transitions (independent edge_change reads - cheap enough
// to run before the transposition table check)
inline void StateUpdate(const State& parent, const RowEntry& entry, State& child) {
    child.corner_slot = entry.slot;
    child.corner_sym = entry.sym;
    const auto& ec = edge_change[entry.demo_rot];
    for (int j = 0; j < kNumProbes; j++) {
        child.pairs[j] = ec[j][parent.pairs[j]];
    }
}


// the value half of the child update (AFTER StateUpdate, on the already
// built child state): 6 independent probe chains (rel -> one 2-bit read in
// the child's heuristic row -> mod-3 recovery from the parent's exact value)
inline void FrameUpdate(const State& child, const Frame& parent_frame,
                        const RowEntry& entry, Frame& child_frame) {
    const auto& rel = edge_rel[entry.sym];
    const uint32_t* hrow = heuristic[entry.slot].data();
    for (int j = 0; j < kNumProbes; j++) {
        const uint16_t r = rel[j][child.pairs[j]];
        child_frame.value[j] = RecoverMod3(parent_frame.value[j],
                                           uint8_t((hrow[r >> 4] >> ((r & 15) << 1)) & 3u));
    }
}


// applies the pair transition of a STANDARD rotation in place (assumed
// legal - no row scan; the searches use the row entries instead). The
// corner part of the state is NOT touched.
inline void RotatePairs(State& state, uint8_t std_rot) {
    const auto& ec = edge_change[kRotStdToNew[std_rot]];
    for (int j = 0; j < kNumProbes; j++) {
        state.pairs[j] = ec[j][state.pairs[j]];
    }
}


// undoes the pair transition of the STANDARD rotation std_rot: the inverse
// rotation's transition (pair_trans[rev] inverts pair_trans[rot] - checked
// in the pair model build). For the walk backs.
inline void RevertPairs(State& state, uint8_t std_rot) {
    const auto& ec = edge_change[kRotStdToNew[uint8_t(std_rot ^ 1)]];
    for (int j = 0; j < kNumProbes; j++) {
        state.pairs[j] = ec[j][state.pairs[j]];
    }
}


// applies one STANDARD rotation to the state through the row scan (the cold
// paths: reconstructions, replays, validation); returns false if the
// rotation is illegal. The scan is at most 16 entries.
bool RotateState(State& state, uint8_t rot);

// like RotateState, but also updates the joint heuristic frame
bool Rotate(State& state, Frame& frame, uint8_t rot);


// the frame values after applying moves (standard rotations) from the
// solved state - the exact values chain from the solved zeros (scramble
// roots)
Frame FrameAfterMoves(const std::vector<uint8_t>& moves);

// the frame values at an arbitrary state: they come from a per-probe
// residue descent to the solved joint state (user input roots; ~0.1-0.5 ms).
// Returns a frame with value 255 on failure.
Frame RootFrame(const State& state);
}
