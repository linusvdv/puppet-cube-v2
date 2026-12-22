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
// The permutation is an involution swapping 1<->2, 5<->6, 9<->10 (identity
// elsewhere), computed as branchless arithmetic instead of the old
// constant-cache arrays (whose divergent-index reads showed up as a stall
// source in the ncu profile; measured end-to-end neutral on the RTX 4070
// - the reads were hidden behind the L2-bound critical path). Valid for
// 0 <= r < 18 in both directions.
CUBE_HOST_DEVICE constexpr inline uint8_t RotNewStdMap(uint8_t r) {
    const unsigned x = r;
    // (x & 3) - 1 wraps to a huge value unless x & 3 is 1 or 2; x >> 2 < 3
    // means x < 12
    const unsigned mask = (((x & 3u) - 1u) < 2u) & ((x >> 2) < 3u);
    return uint8_t(x ^ (3u & -mask));
}


// the 6 heuristic-only cross face pairs: probe kNumProbes+t combines one
// half of each of two DIFFERENT matching cfgs (half = 2*matching probe +
// position within that pair) and reads the face-pair slice of edges
// (edge_a, edge_b). Together with the 6 matching probes (themselves face
// pairs) the frame tracks all 12 face pairs - the state (and with it the
// transposition table) stays the 6 matching cfgs. Exposed as a function,
// not a constexpr array: the device code must not odr-use namespace scope
// objects.
struct CrossProbe {
    uint8_t half_a, half_b;  // 2*j + pos into the state's pairs
    uint8_t edge_a, edge_b;  // the tracked edges (the face pair)
};
constexpr int kNumCrossProbes = 6;
CUBE_HOST_DEVICE constexpr CrossProbe GetCrossProbe(int t) {
    switch (t) {
        case 0: return {0, 4, 0, 3};    // {0,3}:  j0 pos0 x j2 pos0
        case 1: return {1, 5, 8, 11};   // {8,11}: j0 pos1 x j2 pos1
        case 2: return {2, 10, 1, 9};   // {1,9}:  j1 pos0 x j5 pos0
        case 3: return {3, 11, 2, 10};  // {2,10}: j1 pos1 x j5 pos1
        case 4: return {6, 8, 4, 6};    // {4,6}:  j3 pos0 x j4 pos0
        default: return {7, 9, 5, 7};   // {5,7}:  j3 pos1 x j4 pos1
    }
}
constexpr int kNumHeurProbes = kNumProbes + kNumCrossProbes;


// the cfg of cross probe t at a state (assembled from the two matching
// cfgs the cross pair spans)
CUBE_HOST_DEVICE inline uint16_t CrossPairCfg(const State& state, int t) {
    const CrossProbe cp = GetCrossProbe(t);
    int s1, o1, s2, o2;
    UnpackPair(state.pairs[cp.half_a >> 1], s1, o1, s2, o2);
    const int sa = (cp.half_a & 1) ? s2 : s1;
    const int oa = (cp.half_a & 1) ? o2 : o1;
    UnpackPair(state.pairs[cp.half_b >> 1], s1, o1, s2, o2);
    const int sb = (cp.half_b & 1) ? s2 : s1;
    const int ob = (cp.half_b & 1) ? o2 : o1;
    return PackPair(sa, oa, sb, ob);
}


// the joint heuristic values of a state, carried alongside it through the
// search. The tables store the distances mod 3 only (2.84 GiB instead of
// 12 GB), so an exact value can only be recovered from the parent's exact
// value - the values are a pure function of the state (which is why they
// never have to enter the transposition table: two paths reaching the same
// state have the same values), carried for speed. Values 0..5 belong to
// the state's matching probes, 6..11 to the cross face pairs.
struct Frame {
    uint8_t value[kNumHeurProbes];
};


void Init();

// the search heuristic: the max over the 12 per-probe values (admissible and
// consistent; dominates the corner heuristic pointwise)
inline uint8_t MaxHeuristic(const Frame& frame) {
    uint8_t h = 0;
    for (int j = 0; j < kNumHeurProbes; j++) {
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
//   edge_rel[sym*12 + probe][cfg]: the fused slice selector + pair
//     canonicalization -> the flat 2-bit index into the successor's row
//     (probe = the 6 matching probes, then the 6 cross face pairs)
//   sym_change[sym*32 + change]: new sym | h << 3
//   rot_change[sym*18 + conj rot]: the real rotation (demo order)
extern std::vector<uint32_t> corner_change;
extern std::vector<uint32_t> row_index;
extern std::vector<std::array<uint32_t, corner::kNumSym>> slot_image_flag;
extern std::vector<std::array<uint32_t, kRowWords>> heuristic;
extern std::vector<std::array<std::array<uint16_t, kPairCfg>, kNumProbes>> edge_change;  // [demo rot][probe]
extern std::vector<std::array<std::array<uint16_t, kPairCfg>, kNumHeurProbes>> edge_rel;  // [sym][probe]
extern std::vector<std::array<uint8_t, 32>> sym_change;          // [sym][change]
extern std::vector<std::array<uint8_t, 18>> rot_change;          // [sym][conj rot]
extern std::array<uint16_t, kNumHeurProbes> probe_home;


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
    ch.std_rot = RotNewStdMap(ch.demo_rot);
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
// built child state): 6 matching probe chains plus the 6 cross face pairs
// (cfg assembled from the child's matching cfgs) - each an independent
// rel -> 2-bit read in the child's heuristic row -> mod-3 recovery from
// the parent's exact value. Returns false (a partial frame the caller
// discards) as soon as a value reaches prune_bound - the child cannot
// survive the depth bound then, so the remaining lookups are skipped
// (255 = never prune; the frontier search needs complete frames)
inline bool FrameUpdate(const State& child, const Frame& parent_frame,
                        const RowEntry& entry, Frame& child_frame,
                        uint8_t prune_bound = 255) {
    const auto& rel = edge_rel[entry.sym];
    const uint32_t* hrow = heuristic[entry.slot].data();
    for (int j = 0; j < kNumProbes; j++) {
        const uint16_t r = rel[j][child.pairs[j]];
        const uint8_t v = RecoverMod3(parent_frame.value[j],
                                      uint8_t((hrow[r >> 4] >> ((r & 15) << 1)) & 3u));
        if (v >= prune_bound) {
            return false;
        }
        child_frame.value[j] = v;
    }
    for (int t = 0; t < kNumCrossProbes; t++) {
        const uint16_t r = rel[kNumProbes + t][CrossPairCfg(child, t)];
        const uint8_t v =
            RecoverMod3(parent_frame.value[kNumProbes + t],
                        uint8_t((hrow[r >> 4] >> ((r & 15) << 1)) & 3u));
        if (v >= prune_bound) {
            return false;
        }
        child_frame.value[kNumProbes + t] = v;
    }
    return true;
}


// applies the pair transition of a STANDARD rotation in place (assumed
// legal - no row scan; the searches use the row entries instead). The
// corner part of the state is NOT touched.
inline void RotatePairs(State& state, uint8_t std_rot) {
    const auto& ec = edge_change[RotNewStdMap(std_rot)];
    for (int j = 0; j < kNumProbes; j++) {
        state.pairs[j] = ec[j][state.pairs[j]];
    }
}


// undoes the pair transition of the STANDARD rotation std_rot: the inverse
// rotation's transition (pair_trans[rev] inverts pair_trans[rot] - checked
// in the pair model build). For the walk backs.
inline void RevertPairs(State& state, uint8_t std_rot) {
    const auto& ec = edge_change[RotNewStdMap(uint8_t(std_rot ^ 1))];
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
