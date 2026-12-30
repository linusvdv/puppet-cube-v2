#include "self_test.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>

#include "logger.hpp"
#include "utils.hpp"
#include "walk.hpp"

#include "duplicate_rotations.hpp"

namespace edgecov {

namespace {

// finds a corner state at BFS distance `depth` from solved (the discovery
// order is deterministic - always the same X')
bool FindXPrime(uint32_t& x_slot, uint8_t& x_sym, int depth) {
    std::vector<uint8_t> seen(size_t(corner::kNumSlots) * 6, 0);
    std::vector<uint32_t> frontier{0};  // (slot 0, sym 0) = solved
    seen[0] = 1;
    for (int level = 1; level <= depth; level++) {
        std::vector<uint32_t> next;
        for (uint32_t v : frontier) {
            const uint32_t slot = v / 6;
            const uint8_t sym = uint8_t(v % 6);
            for (int rot = 0; rot < kNumRot; rot++) {
                uint32_t nslot = slot;
                uint8_t nsym = sym;
                if (!corner::Rotate(nslot, nsym, uint8_t(rot))) {
                    continue;
                }
                const uint32_t u = nslot * 6 + nsym;
                if (!seen[u]) {
                    seen[u] = 1;
                    next.push_back(u);
                }
            }
        }
        frontier = std::move(next);
    }
    if (frontier.empty()) {
        return false;
    }
    x_slot = frontier[0] / 6;
    x_sym = uint8_t(frontier[0] % 6);
    return true;
}


// enumerates ALL walk_len-move walks from solved and counts the end edge
// states of those ending at X' (the ground truth the sampler must
// reproduce); also returns the total path count (== C[solved][s_max]).
// filter_dup: only the paths with no adjacent DuplicateRotations pair are
// counted (the ground truth of the clean measure, == F[solved][s_max]).
void EnumerateWalks(uint32_t x_slot, uint8_t x_sym, int walk_len,
                    bool filter_dup,
                    std::unordered_map<uint64_t, uint64_t>& counts,
                    uint64_t& total_paths, uint64_t& parity_violations) {
    counts.clear();
    total_paths = 0;
    parity_violations = 0;
    uint8_t moves[16];

    // iterative DFS over all move sequences (no filtering - a path is any
    // legal move sequence); the per level stack entries carry the state
    // forward (em has no cheap inverse here)
    struct Level {
        uint32_t slot;
        uint8_t sym;
        uint8_t e[kNumEdges];
        uint8_t next_rot;
    };
    std::vector<Level> stack(size_t(walk_len) + 1);
    stack[0] = {0, 0, {}, 0};
    for (int i = 0; i < kNumEdges; i++) {
        stack[0].e[i] = uint8_t(2 * i);
    }

    int depth = 0;
    while (depth >= 0) {
        Level& cur = stack[depth];
        if (depth == walk_len) {
            if (cur.slot == x_slot && cur.sym == x_sym) {
                bool clean = true;
                if (filter_dup) {
                    for (int i = 1; i < walk_len; i++) {
                        if (DuplicateRotations::IsDuplicate(moves[i - 1],
                                                            moves[i])) {
                            clean = false;
                            break;
                        }
                    }
                    // the level-2 rule: only one of 2xR / 2xR' counts - the
                    // self-pair (m,m) dies when the equivalent (m',m') is
                    // legal from where the pair starts (stack[i-1])
                    for (int i = 1; i < walk_len && clean; i++) {
                        const uint8_t m = moves[i];
                        if (moves[i - 1] == m && (m & 1) == 0 && m < 12) {
                            uint32_t s2 = stack[i - 1].slot;
                            uint8_t y2 = stack[i - 1].sym;
                            if (corner::Rotate(s2, y2, uint8_t(m ^ 1)) &&
                                corner::Rotate(s2, y2, uint8_t(m ^ 1))) {
                                clean = false;
                            }
                        }
                    }
                }
                if (clean) {
                    total_paths++;
                    uint32_t parity = 0;
                    const uint64_t idx = EncodeEdges(cur.e, &parity);
                    counts[idx]++;
                    const int face = std::count_if(moves, moves + walk_len,
                                                   [](uint8_t r) { return r < 12; });
                    if (parity != uint32_t(face & 1)) {
                        parity_violations++;
                    }
                }
            }
            depth--;
            continue;
        }
        if (cur.next_rot >= kNumRot) {
            depth--;
            continue;
        }
        const uint8_t rot = cur.next_rot++;
        Level child = cur;
        if (!corner::Rotate(child.slot, child.sym, rot)) {
            continue;
        }
        const uint8_t* emr = em[rot];
        for (int i = 0; i < kNumEdges; i++) {
            child.e[i] = emr[child.e[i]];
        }
        child.next_rot = 0;
        moves[depth] = rot;
        stack[depth + 1] = child;
        depth++;
    }
}

}  // namespace


int RunSelfTest(int mode, uint64_t samples, bool filter_dup) {
    const double t0 = [] {
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }();
    if (filter_dup) {
        DuplicateRotations::Initialize();
        mode = kModeAlias;  // the filtered tables exist for alias only
    }

    // ==================== the small case ====================
    // X' at corner distance 3 from solved, slack 2 -> 5-move walks
    constexpr int kDepth = 3;
    constexpr int kSMax = 2;
    constexpr int kWalkLen = kDepth + kSMax;
    uint32_t x_slot = 0;
    uint8_t x_sym = 0;
    if (!FindXPrime(x_slot, x_sym, kDepth)) {
        LOG_CRITICAL("self test: no corner state at distance", kDepth);
    }

    // the prep for X' (the DP must confirm 5-move walks exist)
    PrepConfig prep_config;
    prep_config.x_slot = x_slot;
    prep_config.x_sym = x_sym;
    prep_config.s_max = kSMax;
    prep_config.build_rows = !filter_dup && (mode == kModeRows16 ||
                                             mode == kModeRows32 ||
                                             mode == kModeFused ||
                                             mode == kModeAlias);
    prep_config.build_c_float = mode == kModeNaive;
    prep_config.row_bits = mode == kModeRows32 ? 32 : 16;
    prep_config.keep_double_c = true;
    prep_config.filter_dup = filter_dup;
    Prep prep;
    BuildPrep(prep, prep_config);
    if (prep.dist_solved != kDepth) {
        LOG_CRITICAL("self test: dist[solved] =", prep.dist_solved,
                     "but the X' search wanted", kDepth);
    }
    if (prep.c_solved[kSMax] <= 0) {
        LOG_CRITICAL("self test: X' has no", kWalkLen, "move walks - pick another");
    }
    if (filter_dup && prep.f_solved[kSMax] <= 0) {
        LOG_CRITICAL("self test: X' has no CLEAN", kWalkLen,
                     "move walks - pick another");
    }

    // ==================== the full enumeration ====================
    std::unordered_map<uint64_t, uint64_t> exact;
    uint64_t total_paths = 0;
    uint64_t parity_violations = 0;
    EnumerateWalks(x_slot, x_sym, kWalkLen, filter_dup, exact, total_paths,
                   parity_violations);
    LOG_ALL("self test: enumerated", total_paths, filter_dup ? "CLEAN" : "",
            "walks of length", kWalkLen,
            "to X' = (", x_slot, ",", int(x_sym), ") over", exact.size(),
            "distinct edge states - parity violations:", parity_violations);
    if (parity_violations != 0) {
        LOG_CRITICAL("self test: the enumeration itself violates the parity");
    }
    // the integer identity: the DP's start count must equal the enumerated
    // path count exactly (both far below 2^53) - C for the unfiltered
    // modes, F for the filtered one
    const double dp_start = filter_dup ? prep.f_solved[kSMax]
                                       : prep.c_solved[kSMax];
    if (double(total_paths) != dp_start) {
        LOG_CRITICAL("self test:", filter_dup ? "F" : "C", "[solved][", kSMax,
                     "] =", dp_start, "but the enumeration found", total_paths,
                     "paths");
    }
    LOG_ALL("self test:", filter_dup ? "F" : "C", "[solved][", kSMax,
            "] matches the enumeration exactly");

    // ==================== the sampler (walk dump) ====================
    const std::string dump_path =
        Settings::GetRootPath() + "edge_coverage/cache/selftest_walks.bin";
    RunConfig run_config;
    run_config.k = 0;  // dump only, no checkpoint loop
    run_config.s_max = kSMax;
    run_config.walk_len = kWalkLen;
    run_config.region_div = 64;  // a small bitmap - not used, just allocated
    run_config.mode = mode;
    run_config.early_marks = false;  // the exact gate is about end states
    run_config.dump_walks_path = dump_path;
    run_config.dump_walks_count = samples;
    RunSampling(prep, run_config);

    std::vector<WalkRecord> records;
    {
        std::FILE* file = std::fopen(dump_path.c_str(), "rb");
        if (!file) {
            LOG_CRITICAL("self test: cannot read the walk dump", dump_path);
        }
        std::fseek(file, 0, SEEK_END);
        const long size = std::ftell(file);
        std::fseek(file, 0, SEEK_SET);
        records.resize(size_t(size) / sizeof(WalkRecord));
        if (std::fread(records.data(), sizeof(WalkRecord), records.size(), file) !=
            records.size()) {
            LOG_CRITICAL("self test: short read on the walk dump");
        }
        std::fclose(file);
    }
    if (records.size() != samples) {
        LOG_CRITICAL("self test: expected", samples, "records, got",
                     records.size());
    }

    // ==================== the comparison ====================
    std::unordered_map<uint64_t, uint64_t> empirical;
    uint64_t foreign = 0;
    uint64_t bad_end = 0;
    for (const WalkRecord& rec : records) {
        if (rec.slot != x_slot || rec.sym != x_sym || rec.s != 0 ||
            rec.parity != prep.parity_x) {
            bad_end++;
            continue;
        }
        empirical[rec.idx]++;
        if (exact.find(rec.idx) == exact.end()) {
            foreign++;
        }
    }
    LOG_ALL("self test: sampled", records.size(), "walks -", empirical.size(),
            "distinct end states - foreign states:", foreign,
            "- bad ends:", bad_end);
    if (foreign != 0 || bad_end != 0) {
        LOG_CRITICAL("self test FAILED: the sampler produced states the "
                     "enumeration does not reach");
    }

    // bucket the states by their exact path count and compare the bucket
    // masses (per-state counts are too small at this sample size; a wrong
    // weighting redistributes mass between buckets)
    constexpr int kNumBuckets = 6;
    const uint64_t bucket_max[kNumBuckets] = {1, 2, 4, 8, 16, UINT64_MAX};
    const char* bucket_name[kNumBuckets] = {"1", "2", "3-4", "5-8", "9-16", "16+"};
    double bucket_expected[kNumBuckets] = {};
    uint64_t bucket_observed[kNumBuckets] = {};
    for (const auto& [idx, count] : exact) {
        for (int b = 0; b < kNumBuckets; b++) {
            if (count <= bucket_max[b]) {
                bucket_expected[b] += double(count) / double(total_paths);
                const auto it = empirical.find(idx);
                if (it != empirical.end()) {
                    bucket_observed[b] += it->second;
                }
                break;
            }
        }
    }
    int failures = 0;
    for (int b = 0; b < kNumBuckets; b++) {
        const double expected = bucket_expected[b] * double(samples);
        const double observed = double(bucket_observed[b]);
        if (expected < 1000) {
            continue;
        }
        const double dev = std::abs(observed - expected) / expected;
        const double sigma = 1.0 / std::sqrt(expected);
        LOG_ALL("self test: bucket paths", bucket_name[b], "- expected",
                uint64_t(expected), "observed", uint64_t(observed), "- deviation",
                dev, "=", dev / sigma, "sigma");
        if (dev > std::max(0.05, 6.0 * sigma)) {
            failures++;
        }
    }
    if (failures != 0) {
        LOG_CRITICAL("self test FAILED: the sampled distribution deviates "
                     "from the enumerated one");
    }
    LOG_ALL("self test PASSED (mode", mode, filter_dup ? "filter_dup" : "",
            "-", samples, "walks,",
            (std::chrono::duration<double>(std::chrono::steady_clock::now()
                                               .time_since_epoch())
                 .count() -
             t0),
            "s)");
    return 0;
}

}  // namespace edgecov
