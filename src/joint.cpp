#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "corner.hpp"
#include "cube.hpp"
#include "joint.hpp"
#include "logger.hpp"
#include "piece_geometry.hpp"
#include "rotation.hpp"
#include "utils.hpp"


namespace joint {

// ==================== the runtime tables ====================
// All slot ids are MODULE slots (the corner module's BFS discovery order);
// only the physical row layout uses the renumbered order (below), and
// row_index hides it.

std::vector<uint32_t> corner_change;
std::vector<uint32_t> row_index;
std::vector<std::array<uint32_t, corner::kNumSym>> slot_image_flag;
HeuristicTable heuristic;
std::vector<std::array<std::array<uint16_t, kPairCfg>, kNumProbes>> edge_change;  // [demo rot][probe]
std::vector<std::array<std::array<uint16_t, kPairCfg>, kNumHeurProbes>> edge_rel;  // [sym][probe]
std::vector<std::array<uint8_t, 32>> sym_change;          // [sym][change]
std::vector<std::array<uint8_t, 18>> rot_change;          // [sym][conj demo rot]
std::array<uint16_t, kNumHeurProbes> probe_home{};


namespace {

// pins RotNewStdMap to the historical lookup-table values
constexpr bool RotNewStdMapCheck() {
    constexpr uint8_t ref[18] = {0, 2, 1, 3, 4, 6, 5, 7, 8,
                                 10, 9, 11, 12, 13, 14, 15, 16, 17};
    for (int r = 0; r < 18; r++) {
        if (RotNewStdMap(uint8_t(r)) != ref[r]) {
            return false;
        }
    }
    return true;
}
static_assert(RotNewStdMapCheck(), "RotNewStdMap must reproduce the table");

constexpr int kNumEdges = 12;
// the (slot, marker) combinations of the SECOND tracked edge of a pair cfg
// (the first edge contributes 12*2, the second is indexed over the 11
// remaining slots: kPairCfg = 24 * kSecondEdgeCfg)
constexpr int kSecondEdgeCfg = (kNumEdges - 1) * 2;
constexpr uint64_t kExpectedJoint = uint64_t(corner::kExpectedReachable) * kPairCfg;

// the 12 face pairs (slice order): the E+D+ parallel orbit, then E+D-
constexpr std::array<std::pair<uint8_t, uint8_t>, kNumSlices> kFacePairs{{
    {0, 3}, {0, 8}, {1, 2}, {1, 9}, {4, 5}, {4, 6},
    {2, 10}, {3, 11}, {5, 7}, {6, 7}, {8, 11}, {9, 10},
}};


// pins GetCrossProbe to the matching + face-pair structure
constexpr bool CrossProbesCheck() {
    bool used[kNumProbes * 2] = {};
    for (int t = 0; t < kNumCrossProbes; t++) {
        const CrossProbe cp = GetCrossProbe(t);
        if ((cp.half_a >> 1) == (cp.half_b >> 1)) {
            return false;  // both halves from the same matching probe
        }
        if (used[cp.half_a] || used[cp.half_b]) {
            return false;  // a half is used twice
        }
        used[cp.half_a] = used[cp.half_b] = true;
        const int ea = (cp.half_a & 1) ? kProbes[cp.half_a >> 1].second
                                       : kProbes[cp.half_a >> 1].first;
        const int eb = (cp.half_b & 1) ? kProbes[cp.half_b >> 1].second
                                       : kProbes[cp.half_b >> 1].first;
        if (ea != int(cp.edge_a) || eb != int(cp.edge_b)) {
            return false;
        }
        const int lo = int(std::min(cp.edge_a, cp.edge_b));
        const int hi = int(std::max(cp.edge_a, cp.edge_b));
        bool is_face = false;
        for (const auto& [a, b] : kFacePairs) {
            if (int(a) == lo && int(b) == hi) {
                is_face = true;
                break;
            }
        }
        if (!is_face) {
            return false;
        }
    }
    for (bool u : used) {
        if (!u) {
            return false;
        }
    }
    return true;
}
static_assert(CrossProbesCheck(), "the cross probes must match the probe/face structure");


// ==================== the pair model ====================
// The piece level model of the tracked pairs (the same conventions as the
// exhaustive study): a cfg is (slot, marker) of the first tracked edge x
// (slot, marker) of the second, markers over the slot's 2 orientation
// vectors, the second slot indexed over the 11 remaining slots. Built once
// per Init and freed with it (the derived runtime tables below are its
// compiled-down form).
struct PairModel {
    std::array<std::array<uint16_t, 24>, kNumRot> edge_trans{};               // [std rot][cell]
    std::array<std::array<uint8_t, kNumEdges>, corner::kNumSym> edge_slot_g{}; // [g][slot]
    std::array<std::array<uint16_t, kPairCfg>, kNumRot> pair_trans{};         // [std rot][cfg]
    std::array<std::array<uint16_t, kPairCfg>, corner::kNumSym> pair_conj{};  // [g][cfg]
};

// probe_slice[sym][j] = the slice that answers probe j at witness sym
// (j over the 6 matching probes, then the 6 cross face pairs)
struct ProbeTables {
    std::array<std::array<uint8_t, kNumHeurProbes>, corner::kNumSym> slice{};
};


void BuildPairModel(PairModel& model) {
    piece_geometry::EdgeSymmetryData ed = piece_geometry::BuildEdgeSymmetryData();

    for (int rot = 0; rot < kNumRot; rot++) {
        for (int pos = 0; pos < kNumEdges; pos++) {
            const uint8_t np = ed.idx_piece_rot[rot][pos];
            for (int mk = 0; mk < 2; mk++) {
                if (np == pos) {
                    model.edge_trans[rot][pos * 2 + mk] = uint16_t(pos * 2 + mk);
                    continue;
                }
                const Vec3i d = ed.idx_to_xyz_orient[pos][mk];
                const Vec3i nd = MatVecMul(idx_to_rot_rep[rot].matrix, d);
                model.edge_trans[rot][pos * 2 + mk] =
                    uint16_t(np * 2 + ed.xyz_to_idx_orient[np].at(nd));
            }
        }
    }
    for (int rot = 0; rot < kNumRot; rot++) {  // marker parity invariant
        uint16_t v = 0;
        for (int t = 0; t < kNumEdges; t++) {
            const uint16_t e2 = model.edge_trans[rot][t * 2];
            v |= uint16_t(e2 & 1) << (e2 >> 1);
        }
        if (std::popcount(v) % 2 != 0) {
            LOG_CRITICAL("joint pair model: odd marker flips under a rotation");
        }
    }

    const std::array<Mat3i, corner::kNumSym> sym_mat = piece_geometry::CornerSymmetryGroup();
    for (int s = 0; s < corner::kNumSym; s++) {
        std::array<bool, kNumEdges> seen{};
        for (int t = 0; t < kNumEdges; t++) {
            const uint8_t gt =
                ed.xyz_to_idx_pos[MatVecMul(sym_mat[s], ed.idx_to_xyz_pos[t])];
            model.edge_slot_g[s][t] = gt;
            if (seen[gt]) {
                LOG_CRITICAL("joint pair model: edge slot relabeling not injective");
            }
            seen[gt] = true;
        }
    }
    for (int rot = 0; rot < kNumRot; rot++) {
        for (uint32_t idx = 0; idx < kPairCfg; idx++) {
            const int a = int(idx) / kSecondEdgeCfg;
            const int t = int(idx) % kSecondEdgeCfg;
            const int s1 = a >> 1;
            const int o1 = a & 1;
            const int t2 = t >> 1;
            const int o2 = t & 1;
            const int s2 = t2 + int(t2 >= s1);
            const uint16_t na = model.edge_trans[rot][s1 * 2 + o1];
            const uint16_t nb = model.edge_trans[rot][s2 * 2 + o2];
            if (na / 2 == nb / 2) {
                LOG_CRITICAL("joint pair model: pair transition slot collision");
            }
            model.pair_trans[rot][idx] = PackPair(na / 2, na % 2, nb / 2, nb % 2);
        }
    }
    for (int s = 0; s < corner::kNumSym; s++) {
        for (uint32_t idx = 0; idx < kPairCfg; idx++) {
            const int a = int(idx) / kSecondEdgeCfg;
            const int t = int(idx) % kSecondEdgeCfg;
            const int s1 = a >> 1;
            const int o1 = a & 1;
            const int t2 = t >> 1;
            const int o2 = t & 1;
            const int s2 = t2 + int(t2 >= s1);
            // the orbit identity's relabel: slots relabeled by g, marker
            // indices PRESERVED (validated pointwise in orbit_identity_test)
            model.pair_conj[s][idx] = PackPair(model.edge_slot_g[s][s1], o1,
                                               model.edge_slot_g[s][s2], o2);
        }
    }
    for (int rot = 0; rot < kNumRot; rot++) {
        const int rev = int(GetRevRotation(uint8_t(rot)));
        for (uint32_t i = 0; i < kPairCfg; i++) {
            if (model.pair_trans[rev][model.pair_trans[rot][i]] != i) {
                LOG_CRITICAL("joint pair model: pair_trans inverse mismatch");
            }
        }
    }
    for (int s = 0; s < corner::kNumSym; s++) {  // the slice finishing passes
        std::array<bool, kPairCfg> seen{};       // relabel cfgs bijectively
        for (uint32_t i = 0; i < kPairCfg; i++) {
            if (seen[model.pair_conj[s][i]]) {
                LOG_CRITICAL("joint pair model: pair_conj is not a bijection");
            }
            seen[model.pair_conj[s][i]] = true;
        }
    }
}


// the slice that answers the face pair (a, b) relabeled by sym s (the 12
// face pairs are closed under the relabeling)
int FaceSlice(const PairModel& model, int s, uint8_t a, uint8_t b) {
    int ga = model.edge_slot_g[s][a];
    int gb = model.edge_slot_g[s][b];
    if (ga > gb) {
        std::swap(ga, gb);
    }
    for (int t = 0; t < kNumSlices; t++) {
        if (int(kFacePairs[t].first) == ga && int(kFacePairs[t].second) == gb) {
            return t;
        }
    }
    LOG_CRITICAL("joint probe closure violated");
    return 0;
}

void InitProbeTables(const PairModel& model, ProbeTables& probes) {
    {
        std::array<bool, kNumEdges> covered{};
        for (const auto& [a, b] : kProbes) {
            covered[a] = covered[b] = true;
        }
        for (bool c : covered) {
            if (!c) {
                LOG_CRITICAL("joint probe matching does not cover all 12 edges");
            }
        }
    }
    for (int j = 0; j < kNumProbes; j++) {
        const auto [a, b] = kProbes[j];
        probe_home[j] = PackPair(a, 0, b, 0);
        // tie the runtime table to the compile time solved state (the BFS
        // seeds and the state's kSolvedState must agree on the home cfgs)
        if (probe_home[j] != kSolvedState.pairs[j]) {
            LOG_CRITICAL("joint probe home cfg does not match the solved state");
        }
        for (int s = 0; s < corner::kNumSym; s++) {
            probes.slice[s][j] = uint8_t(FaceSlice(model, s, a, b));
        }
    }
    for (int t = 0; t < kNumCrossProbes; t++) {
        const CrossProbe cp = GetCrossProbe(t);
        probe_home[kNumProbes + t] = PackPair(cp.edge_a, 0, cp.edge_b, 0);
        // the cross home cfg must match the one assembled from the solved
        // state's matching cfgs
        if (CrossPairCfg(kSolvedState, t) != probe_home[kNumProbes + t]) {
            LOG_CRITICAL("joint cross probe home cfg does not match the solved state");
        }
        for (int s = 0; s < corner::kNumSym; s++) {
            probes.slice[s][kNumProbes + t] = uint8_t(FaceSlice(model, s, cp.edge_a, cp.edge_b));
        }
    }
}


// ==================== the joint BFS + the slices ====================
// Two BFS runs (one per face-pair orbit) fill the packed table directly.
// The pointwise orbit identity d_t(X, e) = d_{g(t)}(gXg^-1, relabel_g(e))
// (validated in statistics/orbit_identity_test.cpp) with g = the witness
// sym turns the sym=sigma plane of the rep pair t's BFS into the sym=0
// slice of probe sigma(t): storing the BFS state (slot, sigma, cfg) at
// heuristic[slot]'s row of slice sigma(t) leaves every LIVE (slot, sigma)
// row exactly at its final position. Distances live as 2-bit residues
// (0 = unfilled, residue+1 = filled) while the BFS runs; FinishOrbit then
// applies the field transform (residue+1 -> residue) and the cfg relabel
// per row in place, and every PHANTOM (slot, sigma) row (no raw state
// encodes it - its data is the conjugate sigma^-1 R_slot sigma) copies
// that conjugate's final row via corner::conj_state. The residue scan
// also matches stale frontier members (filled levels congruent mod 3);
// they only ever find filled targets, and the fill count (vs
// kExpectedJoint) terminates the BFS. Peak memory is the 3.05 GB output
// itself plus the corner tables - the old 5.67 GiB byte-per-state BFS
// array and the 1.01 GB slice copy are gone.

constexpr uint32_t kSliceWords = kPairCfg / 16;  // 528 2-bit fields


int RunOrbitBfs(int rep, const std::array<uint8_t, corner::kNumSym>& slice_of_sym,
                const PairModel& model) {
    const auto [a, b] = kFacePairs[rep];
    const uint16_t home = PackPair(a, 0, b, 0);
    // per (slot, sym): the largest distance filled in that row so far.
    // Written at the fill level with a relaxed atomic - the concurrent
    // write is same-value only (levels never overlap, and the ParallelFor
    // join orders the store before the next scan), but the scan's read
    // must not race on the representation. A row with row_max < level
    // holds no distance-level member, so every residue match in it is
    // stale and the scan skips the row outright.
    std::vector<uint16_t> row_max(size_t(corner::kNumSlots)*corner::kNumSym, 0);
    // seed: the solved slot 0, witness 0, at field value (0 % 3) + 1
    uint32_t* seed_row = heuristic[0].data() + slice_of_sym[0]*kSliceWords;
    seed_row[home >> 4] |= 1u << ((home & 15) << 1);
    uint64_t filled = 1;
    for (int level = 0;; level++) {
        const uint8_t want = uint8_t(level % 3 + 1);
        const uint8_t nxt = uint8_t((level + 1) % 3 + 1);
        std::atomic<uint64_t> found{0};
        ParallelFor(corner::kNumSlots, 192, [&](uint64_t lo, uint64_t hi) {
            uint64_t local_found = 0;
            uint16_t list[kPairCfg];
            for (uint64_t slot = lo; slot < hi; slot++) {
                for (int sym = 0; sym < corner::kNumSym; sym++) {
                    if (std::atomic_ref<uint16_t>(
                            row_max[slot*corner::kNumSym + sym])
                                .load(std::memory_order_relaxed) < level) {
                        continue;
                    }
                    uint32_t* row = heuristic[slot].data() +
                                    slice_of_sym[sym]*kSliceWords;
                    uint32_t cnt = 0;
                    for (uint32_t wi = 0; wi < kSliceWords; wi++) {
                        const uint32_t word = std::atomic_ref<uint32_t>(
                                                  row[wi]).load(std::memory_order_relaxed);
                        const uint32_t x = word ^ (want * 0x55555555u);
                        if (((x | (x >> 1)) & 0x55555555u) != 0x55555555u) {
                            for (uint32_t i = 0; i < 16; i++) {
                                if (((word >> (i << 1)) & 3u) == want) {
                                    list[cnt++] = uint16_t((wi << 4) + i);
                                }
                            }
                        }
                    }
                    if (cnt == 0) {
                        continue;
                    }
                    for (int rot = 0; rot < kNumRot; rot++) {
                        uint32_t nslot = uint32_t(slot);
                        uint8_t nsym = uint8_t(sym);
                        if (!corner::Rotate(nslot, nsym, uint8_t(rot))) {
                            continue;
                        }
                        uint32_t* nrow = heuristic[nslot].data() +
                                         slice_of_sym[nsym]*kSliceWords;
                        const uint16_t* tr = model.pair_trans[rot].data();
                        for (uint32_t i = 0; i < cnt; i++) {
                            const uint16_t e2 = tr[list[i]];
                            const uint32_t shift = (e2 & 15) << 1;
                            std::atomic_ref<uint32_t> aw(nrow[e2 >> 4]);
                            if ((aw.load(std::memory_order_relaxed) &
                                 (3u << shift)) == 0 &&
                                (aw.fetch_or(uint32_t(nxt) << shift,
                                             std::memory_order_relaxed) &
                                 (3u << shift)) == 0) {
                                local_found++;
                                std::atomic_ref<uint16_t>(
                                    row_max[nslot*corner::kNumSym + nsym])
                                        .store(uint16_t(level + 1),
                                               std::memory_order_relaxed);
                            }
                        }
                    }
                }
            }
            if (local_found != 0) {
                found.fetch_add(local_found, std::memory_order_relaxed);
            }
        });
        LOG_EXTRA("Joint orbit", rep, "depth", level, ":", found.load());
        filled += uint64_t(found.load());
        if (filled == kExpectedJoint) {
            // level's expansion filled the distance level+1 states
            return level + 2;
        }
        if (found == 0) {
            LOG_CRITICAL("joint BFS stuck at", uint64_t(filled), "/",
                         uint64_t(kExpectedJoint));
        }
        if (level >= 250) {
            LOG_CRITICAL("joint BFS depth overflow");
        }
    }
}


void FinishOrbit(const std::array<uint8_t, corner::kNumSym>& slice_of_sym,
                 const PairModel& model) {
    // pass 1: every all-zero row is a phantom (slot, sym) combo - no raw
    // state encodes it; its data is the conjugate conj_state[s*6+sym] =
    // sigma^-1 R_slot sigma. The copy is RAW (same cfg positions): the
    // transform below then treats it exactly like the conjugate's own live
    // row. The detection must run on the BFS encoding - a live row can be
    // all-ones (every distance = 0 mod 3) but never all-zero
    const uint64_t kExpectedPhantom =
        uint64_t(corner::kNumSlots)*corner::kNumSym - kExpectedJoint/kPairCfg;
    std::atomic<uint64_t> phantom_cnt{0};
    ParallelFor(corner::kNumSlots, 4096, [&](uint64_t lo, uint64_t hi) {
        for (uint64_t s = lo; s < hi; s++) {
            for (int sym = 0; sym < corner::kNumSym; sym++) {
                uint32_t* row = heuristic[s].data() + slice_of_sym[sym]*kSliceWords;
                bool phantom = true;
                for (uint32_t wi = 0; wi < kSliceWords; wi++) {
                    if (row[wi] != 0) {
                        phantom = false;
                        break;
                    }
                }
                if (!phantom) {
                    continue;
                }
                phantom_cnt.fetch_add(1, std::memory_order_relaxed);
                const uint32_t enc = corner::conj_state[s*corner::kNumSym + sym];
                const uint32_t* src = heuristic[enc >> 3].data() +
                                      slice_of_sym[enc & 7]*kSliceWords;
                std::memcpy(row, src, kSliceWords*sizeof(uint32_t));
            }
        }
    });
    if (phantom_cnt.load() != kExpectedPhantom) {
        LOG_CRITICAL("joint phantom row count", uint64_t(phantom_cnt.load()), "/",
                     uint64_t(kExpectedPhantom));
    }
    // pass 2: per row in place the field transform (residue+1 -> residue,
    // unfilled stays 0) and the cfg relabel
    ParallelFor(corner::kNumSlots, 4096, [&](uint64_t lo, uint64_t hi) {
        std::array<uint8_t, kPairCfg> vals{};
        uint32_t words[kSliceWords];
        for (uint64_t s = lo; s < hi; s++) {
            for (int sym = 0; sym < corner::kNumSym; sym++) {
                uint32_t* row = heuristic[s].data() + slice_of_sym[sym]*kSliceWords;
                for (uint32_t e = 0; e < kPairCfg; e++) {
                    vals[e] = uint8_t((row[e >> 4] >> ((e & 15) << 1)) & 3u);
                }
                const uint16_t* pc = model.pair_conj[sym].data();
                std::memset(words, 0, sizeof(words));
                for (uint32_t e = 0; e < kPairCfg; e++) {
                    const uint16_t c = pc[e];
                    words[c >> 4] |= (vals[e] != 0 ? uint32_t(vals[e] - 1) : 0)
                                     << ((c & 15) << 1);
                }
                std::memcpy(row, words, sizeof(words));
            }
        }
    });
}


void BuildSlices(const PairModel& model) {
    heuristic.assign(corner::kNumSlots, {});
    corner::EnsureConjState();
    std::array<bool, kNumSlices> done{};
    for (int rep = 0; rep < kNumSlices; rep++) {
        if (done[rep]) {
            continue;
        }
        // the orbit of kFacePairs[rep] under the 6 witness syms: sigma's
        // BFS plane answers the slice FaceSlice(sigma, rep) (the face
        // pairs' group stabilizers are trivial, so the 6 images differ)
        std::array<uint8_t, corner::kNumSym> slice_of_sym{};
        for (int s = 0; s < corner::kNumSym; s++) {
            slice_of_sym[s] = uint8_t(FaceSlice(model, s, kFacePairs[rep].first,
                                                kFacePairs[rep].second));
            if (done[slice_of_sym[s]]) {
                LOG_CRITICAL("joint orbit relabeling not injective at slice", rep);
            }
            done[slice_of_sym[s]] = true;
        }
        const int levels = RunOrbitBfs(rep, slice_of_sym, model);
        FinishOrbit(slice_of_sym, model);
        LOG_EXTRA("joint orbit", rep, "(", int(kFacePairs[rep].first),
                  int(kFacePairs[rep].second), "):", levels, "levels");
    }
    corner::conj_state.clear();
    corner::conj_state.shrink_to_fit();
}


// ==================== the derived runtime tables ====================
// Functions of the corner module + the geometry + the constants - rebuilt
// at every startup so they can never go stale against the persisted
// heuristic file. The 16-entry row layout needs every 18-legal slot
// followed by a <=14-legal slot (its row overflows by 2 into the
// successor's); the module slot order has 8,552 such conflicts, so the
// physical rows live in a renumbered order A[0], B[0], A[1], B[1], ...
// (A = n<=14, B = n==18, C = n==16) and row_index maps the module slot to
// its row base, absorbing both the renumbering and the +2 displacement.

void BuildDerivedTables(const PairModel& model, const ProbeTables& probes) {
    std::vector<uint8_t> n_legal(corner::kNumSlots);
    ParallelFor(corner::kNumSlots, 8192, [&](uint64_t lo, uint64_t hi) {
        for (uint64_t s = lo; s < hi; s++) {
            int n = 0;
            for (int c = 0; c < kNumRot; c++) {
                if (corner::slot_move[s][c] != corner::kIllegalMove) {
                    n++;
                }
            }
            n_legal[s] = uint8_t(n);
        }
    });
    std::vector<uint32_t> a_list, b_list, c_list;
    a_list.reserve(corner::kNumSlots);
    for (uint32_t s = 0; s < corner::kNumSlots; s++) {
        if (n_legal[s] <= 14) {
            a_list.push_back(s);
        } else if (n_legal[s] == 16) {
            c_list.push_back(s);
        } else {
            b_list.push_back(s);
        }
    }
    if (b_list.size() >= a_list.size()) {
        LOG_CRITICAL("joint row layout: not enough <=14 slots to interleave");
    }
    std::vector<uint32_t> demo_to_module;
    demo_to_module.reserve(corner::kNumSlots);
    for (size_t i = 0; i < b_list.size(); i++) {
        demo_to_module.push_back(a_list[i]);
        demo_to_module.push_back(b_list[i]);
    }
    for (size_t i = b_list.size(); i < a_list.size(); i++) {
        demo_to_module.push_back(a_list[i]);
    }
    for (uint32_t s : c_list) {
        demo_to_module.push_back(s);
    }
    std::vector<uint8_t> displace_bit(corner::kNumSlots, 0);
    for (uint32_t p = 0; p < corner::kNumSlots; p++) {
        // displaced iff the predecessor's row overflowed (n == 18)
        displace_bit[p] =
            uint8_t(p > 0 && n_legal[demo_to_module[p - 1]] == 18);
    }
    // the exact layout invariant: a row's entries must stop before the next
    // row's (possibly displaced) start, i.e. n + 2*displace <= 16 + the
    // successor's displacement (an 18-legal row relies on its successor
    // being displaced). The LAST row may overflow by 2 into the +2 slack of
    // kRowArea.
    for (uint32_t p = 0; p + 1 < corner::kNumSlots; p++) {
        if (uint32_t(n_legal[demo_to_module[p]]) + 2u * displace_bit[p] >
            16u + 2u * displace_bit[p + 1]) {
            LOG_CRITICAL("joint row layout: packing violation at", p);
        }
    }
    if (uint32_t(n_legal[demo_to_module[corner::kNumSlots - 1]]) +
            2u * displace_bit[corner::kNumSlots - 1] > 18u) {
        LOG_CRITICAL("joint row layout: packing violation at the last row");
    }

    // corner_change + row_index: the legal rotations only, pairs ascending,
    // S' (the highest rotation) last = the row terminator. The entries carry
    // the MODULE successor slot.
    corner_change.assign(size_t(kRowArea), 0);
    row_index.assign(corner::kNumSlots, 0);
    ParallelFor(corner::kNumSlots, 4096, [&](uint64_t lo, uint64_t hi) {
        for (uint64_t p = lo; p < hi; p++) {
            const uint32_t sigma = demo_to_module[p];
            const uint32_t base = uint32_t(p) * 16 + 2u * displace_bit[p];
            row_index[sigma] = base;
            uint32_t k = 0;
            for (int pair = 0; pair < 9; pair++) {
                const uint32_t packed0 =
                    corner::slot_move[sigma][RotNewStdMap(uint8_t(2 * pair))];
                if (packed0 == corner::kIllegalMove) {
                    continue;  // the whole pair is illegal at this slot
                }
                for (int d = 0; d < 2; d++) {
                    const uint32_t packed =
                        d == 0 ? packed0
                               : corner::slot_move[sigma]
                                     [RotNewStdMap(uint8_t(2 * pair + 1))];
                    if (packed == corner::kIllegalMove) {
                        LOG_CRITICAL("joint row layout: pair legality violated");
                    }
                    corner_change[base + k + uint32_t(d)] =
                        (uint32_t(pair) << 27) |
                        (((packed >> 22) & 31u) << 22) |
                        (packed & corner::kSlotIdMask);
                }
                k += 2;
            }
            if (k != n_legal[sigma] ||
                (corner_change[base + k - 1] >> 27) != 8) {
                LOG_CRITICAL("joint row layout: length or terminator mismatch");
            }
        }
    });

    // slot_image_flag: the stabilizer-corrected module slot (h outside the
    // class stabilizer keeps the zero fill - the module never produces it)
    slot_image_flag.assign(corner::kNumSlots, {});
    ParallelFor(corner::kNumSlots, 2048, [&](uint64_t lo, uint64_t hi) {
        for (uint64_t sigma = lo; sigma < hi; sigma++) {
            for (int h = 0; h < corner::kNumSym; h++) {
                const uint32_t next_m = corner::slot_image[sigma][h];
                if (next_m == corner::kIllegalMove) {
                    continue;
                }
                slot_image_flag[sigma][h] = next_m;
            }
        }
    });

    // the tiny tables
    edge_change.assign(kNumRot, {});
    for (int r = 0; r < kNumRot; r++) {
        const int rs = RotNewStdMap(uint8_t(r));
        for (int j = 0; j < kNumProbes; j++) {
            for (uint32_t cfg = 0; cfg < kPairCfg; cfg++) {
                edge_change[r][j][cfg] = model.pair_trans[rs][cfg];
            }
        }
    }
    edge_rel.assign(corner::kNumSym, {});
    for (int sym = 0; sym < corner::kNumSym; sym++) {
        for (int j = 0; j < kNumHeurProbes; j++) {
            const uint16_t slice_base = uint16_t(probes.slice[sym][j] * kPairCfg);
            for (uint32_t cfg = 0; cfg < kPairCfg; cfg++) {
                edge_rel[sym][j][cfg] = uint16_t(slice_base + model.pair_conj[sym][cfg]);
            }
        }
    }
    sym_change.assign(corner::kNumSym, {});
    rot_change.assign(corner::kNumSym, {});
    for (int sym = 0; sym < corner::kNumSym; sym++) {
        for (int change = 0; change < corner::kMaxSymChanges; change++) {
            sym_change[sym][change] =
                corner::sym_change[size_t(change) * corner::kNumSym + sym];
        }
        std::array<uint8_t, kNumRot> inv{};
        for (int r = 0; r < kNumRot; r++) {
            inv[corner::conj_rot[size_t(sym) * kNumRot + r]] = uint8_t(r);
        }
        for (int c = 0; c < kNumRot; c++) {
            rot_change[sym][c] = RotNewStdMap(inv[RotNewStdMap(uint8_t(c))]);
        }
    }
}


// the startup sanity check: the row scan must agree with the corner module
// everywhere it is sampled, rotations must round trip through the pair
// transitions along reachable states, and a few full frames must survive
// the descent (catches a stale joint_heuristic.bin against changed
// conventions)
void LightCheck() {
    std::mt19937_64 rng(20261221);
    for (int k = 0; k < 20000; k++) {
        const uint32_t slot = uint32_t(rng() % corner::kNumSlots);
        const uint8_t sym = uint8_t(rng() % 6);
        const uint8_t rot = uint8_t(rng() % kNumRot);
        uint32_t s2 = slot;
        uint8_t y2 = sym;
        const bool legal = corner::Rotate(s2, y2, rot);
        State state{};
        state.corner_slot = slot;
        state.corner_sym = sym;
        Frame frame{};
        if (Rotate(state, frame, rot) != legal ||
            (legal && (state.corner_slot != s2 || state.corner_sym != y2))) {
            LOG_CRITICAL("joint table check failed at slot", slot, "sym", sym, "rot", rot);
        }
    }
    for (int w = 0; w < 3; w++) {
        // a random legal walk from solved (reachable states only - the
        // ~1.3% phantom (slot, sym) combinations of the reduction need
        // neither invert nor have legal successors)
        std::vector<uint8_t> moves;
        std::vector<State> walk_states;
        State state = kSolvedState;
        walk_states.push_back(state);
        for (int m = 0; m < 60; m++) {
            const uint8_t rot = uint8_t(rng() % kNumRot);
            if (!RotateState(state, rot)) {
                continue;
            }
            moves.push_back(rot);
            walk_states.push_back(state);
        }
        const State end_state = state;
        // every made move must revert exactly (the corner through the
        // inverse rotation, the pairs through the inverse transition)
        for (size_t m = moves.size(); m-- > 0;) {
            joint::RevertPairs(state, moves[m]);
            corner::Rotate(state.corner_slot, state.corner_sym, GetRevRotation(moves[m]));
            if (state != walk_states[m]) {
                LOG_CRITICAL("joint revert check failed at walk step", m);
            }
        }
        const Frame walked = FrameAfterMoves(moves);
        const Frame descended = RootFrame(end_state);
        for (int j = 0; j < kNumHeurProbes; j++) {
            if (descended.value[j] != walked.value[j]) {
                LOG_CRITICAL("joint frame check failed: probe", j, "walked",
                             walked.value[j], "descended", descended.value[j]);
            }
        }
    }
}

}  // namespace


// ==================== the runtime ====================

namespace {

// the shared row scan of RotateState/Rotate: finds rot's entry in the row
// of the current (slot, sym), applies the state update (and the frame
// update when a frame is given); returns false if the rotation is illegal
bool ApplyRotation(State& state, Frame* frame, uint8_t rot) {
    const uint8_t demo_rot = RotNewStdMap(rot);
    const uint32_t base = row_index[state.corner_slot];
    for (uint32_t i = 0; i < kNumRot; i++) {
        const RowEntry ch = RowDecode(base, state.corner_sym, i);
        if (ch.demo_rot == demo_rot) {
            State child_state;
            StateUpdate(state, ch, child_state);
            Frame child_frame;
            if (frame != nullptr) {
                FrameUpdate(child_state, *frame, ch, child_frame);
            }
            state = child_state;
            if (frame != nullptr) {
                *frame = child_frame;
            }
            return true;
        }
        if (ch.conj == kNumRot - 1) {
            break;  // S' terminates the row
        }
    }
    return false;
}

}  // namespace


bool RotateState(State& state, uint8_t rot) {
    return ApplyRotation(state, nullptr, rot);
}


bool Rotate(State& state, Frame& frame, uint8_t rot) {
    return ApplyRotation(state, &frame, rot);
}


Frame FrameAfterMoves(const std::vector<uint8_t>& moves) {
    State state = kSolvedState;  // the solved corner slot is 0 (hard-checked in corner::Init)
    Frame frame{};
    for (uint8_t rot : moves) {
        if (!Rotate(state, frame, rot)) {
            LOG_CRITICAL("joint::FrameAfterMoves hit an illegal rotation", rot);
        }
    }
    return frame;
}


namespace {

// the raw residue of probe j at (slot, sym, cfg)
inline uint8_t ProbeResidue(uint32_t slot, uint8_t sym, uint16_t cfg, int j) {
    const uint16_t r = edge_rel[sym][j][cfg];
    const auto& row = heuristic[slot];
    return uint8_t((row[r >> 4] >> ((r & 15) << 1)) & 3u);
}

}  // namespace


Frame RootFrame(const State& state) {
    Frame result{};
    for (int j = 0; j < kNumHeurProbes; j++) {
        // per probe, follow residue-decreasing children down to the solved
        // joint state (the raw joint graph is undirected, so this always
        // succeeds); the step count is the probe's exact distance
        uint32_t slot = state.corner_slot;
        uint8_t sym = state.corner_sym;
        uint16_t cfg = j < kNumProbes ? state.pairs[j]
                                      : CrossPairCfg(state, j - kNumProbes);
        uint8_t r = ProbeResidue(slot, sym, cfg, j);
        int steps = 0;
        while (!(slot == 0 && sym == 0 && cfg == probe_home[j])) {
            bool stepped = false;
            const uint32_t base = row_index[slot];
            for (uint32_t i = 0; i < kNumRot && !stepped; i++) {
                const RowEntry ch = RowDecode(base, sym, i);
                // the edge_change rows are identical for every probe
                const uint16_t next_cfg = edge_change[ch.demo_rot][j < kNumProbes ? j : 0][cfg];
                const uint8_t bits = ProbeResidue(ch.slot, ch.sym, next_cfg, j);
                if (bits == uint8_t((r + 2) % 3)) {
                    slot = ch.slot;
                    sym = ch.sym;
                    cfg = next_cfg;
                    r = bits;
                    steps++;
                    stepped = true;
                }
                if (ch.conj == kNumRot - 1) {
                    break;
                }
            }
            if (!stepped || steps > 250) {
                // an illegal (slot, sym, pairs) combination - not reachable
                result.value[j] = 255;
                return result;
            }
        }
        result.value[j] = uint8_t(steps);
    }
    return result;
}


void Init() {
    // the generation-only pair model + probe tables: locals of Init, freed
    // with it (the runtime tables below are their compiled-down form)
    PairModel model;
    BuildPairModel(model);
    ProbeTables probes;
    InitProbeTables(model, probes);
    // the segmented heuristic table needs its own load/save path (the file
    // stays the flat row sequence)
    if (progress_hook) {
        progress_hook("[2/3] Joint Heuristic");
    }
    const std::string path = GetFilePath("joint_heuristic.bin");
    bool loaded = false;
    if (!no_file_io) {
        if (std::FILE* read_file = std::fopen(path.c_str(), "rb")) {
            heuristic.assign(corner::kNumSlots);
            loaded = true;
            for (auto& seg : heuristic.segs) {
                loaded = loaded && std::fread(seg.data(), sizeof(HeuristicTable::Row),
                                              seg.size(), read_file) == seg.size();
            }
            std::fclose(read_file);
            if (loaded) {
                LOG_ALL("[2/3] Joint Heuristic read from file");
                LOG_MEMORY();
            }
            else {
                // a truncated file (e.g. the remains of a failed write)
                // regenerates instead of bricking the start
                LOG_WARNING("[2/3] Joint Heuristic was not able to read file", path,
                            "- regenerating");
            }
        }
    }
    if (!loaded) {
        LOG_ALL("[2/3] Joint Heuristic precompute ...");
        BuildSlices(model);
        LOG_MEMORY();
        if (!no_file_io) {
            SaveFileAtomic("[2/3] Joint Heuristic", path, [&](std::FILE* write_file) {
                bool ok = true;
                for (const auto& seg : heuristic.segs) {
                    ok = ok && std::fwrite(seg.data(), sizeof(HeuristicTable::Row),
                                           seg.size(), write_file) == seg.size();
                }
                return ok;
            });
        }
    }
    BuildDerivedTables(model, probes);
    LightCheck();
}
}
