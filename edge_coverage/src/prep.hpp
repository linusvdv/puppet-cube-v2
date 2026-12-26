#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "common.hpp"
#include "corner.hpp"
#include "rotation.hpp"

namespace edgecov {

// the duplicate-rotation filtered walker (--filter_dup): the walk measure
// becomes uniform over the 31-paths with NO adjacent DuplicateRotations
// pair ("clean" paths). The row tables are tracked per LAST move: the
// alias row of (combo, s, last) is the pre-masked conditional
// distribution, so the kernel only carries one extra byte. L = kLastNone
// is the walk start (no previous move, no mask).
constexpr int kLastNone = 18;
constexpr int kNumLast = 19;

// the piece level edge transition [std rot][2*slot + marker] ->
// 2*new_slot + new_marker: the solver's own model, a verbatim port of
// joint.cpp BuildPairModel::edge_trans (markers over the slot's 2
// orientation vectors; a slice move turns the two outer layers - the
// solver's bookkeeping convention M = R + L')
extern uint8_t em[kNumRot][24];


// the precomputed sampling tables for one fixed corner state X
// (X = (x_slot, x_sym), every walk ends at X after walk_len moves)
struct Prep {
    uint32_t x_slot = 0;
    uint8_t x_sym = 0;
    int s_max = 4;  // the slack range of the C table (walk_len - dist[solved])
    bool filter_dup = false;  // rows16_f / f_solved are valid

    std::vector<uint8_t> dist;    // [slot*6 + sym], distance to X, 0xFF = unreachable
    std::vector<double> c;        // [s][slot*6 + sym], # paths of length dist+s from the state to X
    std::vector<float> c_float;   // the same as float (naive sampling mode)
    std::vector<uint16_t> rows16; // [(slot*6+sym)*(s_max+1) + s][18], cumulative u16 (rows mode)
    std::vector<float> rows32;    // the same layout, normalized cumulative fp32

    // the FILTERED tables (filter_dup only; rows16_f is in the RENUMBERED
    // usable-combo space, unlike rows16): [(new_combo*(s_max+1) + s)*kNumLast
    // + last][18] cumulative u16 - one masked row per previous move
    // (L = kLastNone: the walk start). The filtered mode builds NO raw
    // rows16 at all.
    std::vector<uint16_t> rows16_f;

    // scalars of interest (restored by the prep cache even without the arrays)
    int dist_solved = -1;      // dist[solved corner state], 27 for the default X
    double c_solved[8] = {};   // C[solved][s] for s = 0..s_max (s_max <= 7)
    double f_solved[8] = {};   // the filtered twin: # CLEAN paths of length
                               // dist+s from solved to X (filter_dup only)
    uint64_t visited = 0;      // BFS reachability count from X (== kExpectedReachable)
    int max_level = -1;        // the eccentricity of X (diagnostic)
    uint8_t parity_x = 0;      // the corner permutation parity of X (== edge parity)
    std::vector<uint8_t> descent;  // one solved -> X path (dist_solved moves)

    // the usable-state renumbering (NOT cached - recomputed from dist after a
    // cache load, ~1 s): a walk of walk_len = dist_solved + s_max moves can
    // only ever visit (v, s) rows with dist(solved,v) + dist(v,X) + s <=
    // walk_len. Those combos get contiguous new ids [0, num_usable); the
    // alias/fused tables are indexed in the new space (about 300x smaller).
    // new_of_old[old] = the new combo id, or kNotUsable.
    std::vector<uint32_t> new_of_old;  // [old combo]
    std::vector<uint32_t> old_of_new;  // [new combo]
    uint32_t num_usable = 0;
    uint32_t zero_rounded_moves = 0;   // moves with C > 0 but u16 weight 0
    double zero_rounded_mass = 0;      // the worst per-row relative loss
};


constexpr uint32_t kNotUsable = 0xFFFFFFFFu;


struct PrepConfig {
    uint32_t x_slot = 0;
    uint8_t x_sym = 0;
    int s_max = 4;
    bool build_c_float = false;  // naive sampling mode
    bool build_rows = false;     // rows sampling mode
    int row_bits = 16;           // 16 (u16) or 32 (fp32)
    bool keep_double_c = false;  // diagnostics / the self test keep C[solved][*]
    bool filter_dup = false;     // build the duplicate-filtered tables
                                 // (rows16_f, in new space) instead of the
                                 // raw rows16; incompatible with build_rows
};


void BuildEm();
bool IsLiveCombo(uint32_t slot, uint8_t sym);

// BFS + the C DP (+ the requested output arrays). Validates: live combo,
// visited == kExpectedReachable, and C[solved][s_max] > 0 when
// require_paths (a walk of walk_len = dist[solved] + s_max exists).
void BuildPrep(Prep& prep, const PrepConfig& config, bool require_paths = true);

// computes prep.new_of_old / old_of_new / num_usable from prep.dist (a BFS
// from solved + the usability filter). Called at the end of BuildPrep and
// after every cache load - the renumbering is never cached.
void BuildRenumbering(Prep& prep);

// the prep cache (keyed by the config; only the built arrays are stored).
// LoadPrepCache returns false when there is no matching cache file.
bool LoadPrepCache(Prep& prep, const PrepConfig& config, const std::string& path);
void SavePrepCache(const Prep& prep, const std::string& path);

}  // namespace edgecov
