#pragma once

#include <string>

#include "prep.hpp"

namespace edgecov {

// 0 = rows16 (u16 cumulative rows), 1 = rows32 (fp32), 2 = naive (C +
// dist), 3 = fused (rows16 repackaged with the successor transition per
// rotation: one row read per move serves sampling, successor AND slack
// update - generated on device at startup, bit-identical walks to rows16),
// 4 = alias (Walker alias sampling: ONE 4-byte entry per rotation
// {threshold u16, alias u8} + a per-combo transition table - no scan at
// all, the trans load of the drawn column issues in parallel with the
// entry load; distribution-exact to ~1e-5, NOT walk-identical to rows16)
constexpr int kModeRows16 = 0;
constexpr int kModeRows32 = 1;
constexpr int kModeNaive = 2;
constexpr int kModeFused = 3;
constexpr int kModeAlias = 4;

// one dumped walk record (binary layout, 72 bytes) - the checker replays
// these move lists through the solver
struct WalkRecord {
    uint8_t moves[34];  // the walk's rotations (standard order), walk_len used
    uint8_t e[12];      // the final edges: e[piece] = 2*slot + marker
    uint32_t slot;      // the final corner slot (== x_slot)
    uint8_t sym;        // the final corner sym (== x_sym)
    uint8_t s;          // the final slack (== 0)
    uint8_t parity;     // the final edge permutation parity (== parity_x)
    uint8_t reserved;
    uint32_t reserved2;
    uint64_t idx;       // the encoded (permuted) edge state id
};
static_assert(sizeof(WalkRecord) == 72, "the record layout is part of the dump format");

struct RunConfig {
    uint64_t k = 0;
    uint64_t seed = 0;
    int s_max = 4;
    int walk_len = 31;
    int region_div = 8;
    int mode = kModeAlias;
    int interleave = 4;  // walks per thread (1 | 2 | 4 | 8) - overlaps the
                         // per-walk load chains of independent walks
    bool early_marks = true;  // mark edge states when a walk passes X
                              // before the final move (free witnesses)
    bool permute_index = false;
    uint64_t checkpoint_base = 1000000;
    int num_devices = 0;  // 0 = all gpus; the walk indices split contiguously
    double sync_period_s = 300.0;  // the sync/merge cadence: segments sized
                                   // to ~this many seconds of walking (the
                                   // geometric checkpoints stay in the log
                                   // while they are denser); 0 = only the
                                   // geometric checkpoints
    uint64_t solve_tail = 0;  // 0 = off; else stop the walk at the first sync
                              // where the unhit count is <= this and return
                              // the unhit idxs (the caller solves them)
    std::string dump_walks_path;
    uint64_t dump_walks_count = 0;
    std::string dump_bitmap_path;
};

// uploads the prep tables to the device and runs the sync/merge sampling
// loop (incl. the requested dumps). Hard-exits on cuda errors (a failed
// bitmap allocation suggests a smaller --region_div). Returns the unhit
// idxs when the --solve_tail trigger fired (empty otherwise - full
// coverage or k reached); the walks are a pure function of the walk index,
// so the returned set is exact but WHICH sync point triggers is
// timing-dependent (the segment boundaries follow the measured rate).
std::vector<uint64_t> RunSampling(const Prep& prep, const RunConfig& config);

}  // namespace edgecov
