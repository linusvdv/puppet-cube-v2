#include <array>
#include <atomic>
#include <cstdint>
#include <random>
#include <thread>
#include <vector>

#include "corner.hpp"
#include "cube.hpp"
#include "joint.hpp"
#include "logger.hpp"
#include "rotation.hpp"
#include "settings.hpp"
#include "tablebase.hpp"
#include "utils.hpp"

namespace tablebase {
// the all-ones entry marker can not collide with a real entry (pairs[1] <
// 528 keeps bits 50..55 of the low word zero)
constexpr TBEntry kEmptyTBEntry = {~uint64_t(0), ~uint64_t(0)};

// this will always have 2 hash functions
constexpr double kLoadFactor = 0.8;

constexpr std::array<uint64_t, 10> kTablebaseExpectedPosCnt = {
    1,
    18,
    219,
    2508,
    27455,
    285354,
    2851989,
    27654873,
    261697962,
    2430549703
};


std::vector<Tablebase> tablebase_depths;


void InitTablebaseEmpty(uint64_t num_elements, Tablebase& tablebase) {
    // compute tablebase size
    uint64_t size = std::max(uint64_t(double(num_elements)/kLoadFactor/kBucketSize/2), uint64_t(64));
    tablebase.assign(size*2, {kEmptyTBEntry, kEmptyTBEntry});
}


bool TablebaseInsert(Tablebase& tablebase, State state, std::mt19937& gen) {
    std::uniform_int_distribution<> dist_hash(0, 1);
    std::uniform_int_distribution<> dist_bucket_idx(0, kBucketSize-1);
    uint64_t size = tablebase.size()>>1;
    for (int i = 0; i < 1000; i++) { // NOLINT MAX allowed random shuffling
        uint64_t lo = PackStateLow(state);
        uint64_t hi = PackStateHigh(state);
        uint64_t idx1 = StateHash1(lo, hi) % size;
        for (int j = 0; j < kBucketSize; j++) {
            if (tablebase[idx1][j].lo == lo && tablebase[idx1][j].hi == hi) { // already in tablebase
                return false;
            }
            if (tablebase[idx1][j].lo == kEmptyTBEntry.lo) { // inserted tablebase
                tablebase[idx1][j] = {lo, hi};
                return true;
            }
        }
        uint64_t idx2 = StateHash2(lo, hi) % size;
        for (int j = 0; j < kBucketSize; j++) {
            if (tablebase[idx2+size][j].lo == lo && tablebase[idx2+size][j].hi == hi) { // already in tablebase
                return false;
            }
            if (tablebase[idx2+size][j].lo == kEmptyTBEntry.lo) { // inserted tablebase
                tablebase[idx2+size][j] = {lo, hi};
                return true;
            }
        }
        // No space to insert element move a random one out of the 2*kBucketSize
        // repeat the process with the new randomly selected element O(log(size)) average
        if (dist_hash(gen) == 0) {
            int bucket_idx = dist_bucket_idx(gen);
            TBEntry evicted = tablebase[idx1][bucket_idx];
            tablebase[idx1][bucket_idx] = {lo, hi};
            state = UnpackState(evicted.lo, evicted.hi);
        }
        else {
            int bucket_idx = dist_bucket_idx(gen);
            TBEntry evicted = tablebase[idx2+size][bucket_idx];
            tablebase[idx2+size][bucket_idx] = {lo, hi};
            state = UnpackState(evicted.lo, evicted.hi);
        }
    }
    LOG_CRITICAL("Tablebase: BCHT set could not be constructed because of a too high load factor!");
    return false;
}


bool TablebaseContains(const Tablebase& tablebase, const State& state) {
    uint64_t size = tablebase.size()>>1;
    uint64_t lo = PackStateLow(state);
    uint64_t hi = PackStateHigh(state);
    uint64_t idx1 = StateHash1(lo, hi) % size;
    for (int j = 0; j < kBucketSize; j++) {
        TBEntry save_value = tablebase[idx1][j];
        if (save_value.lo == lo && save_value.hi == hi) { // already in tablebase
            return true;
        }
        if (save_value.lo == kEmptyTBEntry.lo) { // empty
            return false;
        }
    }
    uint64_t idx2 = StateHash2(lo, hi) % size;
    for (int j = 0; j < kBucketSize; j++) {
        TBEntry save_value = tablebase[idx2+size][j];
        if (save_value.lo == lo && save_value.hi == hi) { // already in tablebase
            return true;
        }
        if (save_value.lo == kEmptyTBEntry.lo) { // empty
            return false;
        }
    }
    return false;
}


bool Contains(const State& state) {
    return TablebaseContains(tablebase_depths.back(), state);
}

bool Contains(const State& state, int depth) {
    return TablebaseContains(tablebase_depths[depth], state);
}


void GenerateDepth(const Tablebase& tb_prev_depth, const Tablebase& tb_cur_depth, Tablebase& tb_next_depth, uint64_t next_size, std::mt19937& gen) {
    uint64_t next_tb_depth_cnt = 0;
    InitTablebaseEmpty(next_size, tb_next_depth);

    // parallel scan: collect the insert candidates in (idx, bucket, rot)
    // order; the order defines the rng stream of the sequential inserts
    // below (the random walk of the cuckoo hashing), so the tablebase stays
    // reproducible across thread counts
    constexpr uint64_t kScanBlockSize = 1024;
    const uint64_t num_elements = tb_cur_depth.size()*kBucketSize;
    const uint64_t num_blocks = (num_elements+kScanBlockSize-1)/kScanBlockSize;
    std::vector<std::vector<State>> block_candidates(num_blocks);
    {
        std::atomic<uint64_t> next_block(0);
        std::vector<std::jthread> threads;
        threads.reserve(Settings::GetNumThreads());
        for (int thread = 0; thread < Settings::GetNumThreads(); thread++) {
            threads.emplace_back([&](){
                uint64_t block;
                while ((block = next_block.fetch_add(1, std::memory_order_relaxed)) < num_blocks) {
                    std::vector<State>& candidates = block_candidates[block];
                    for (uint64_t element = block*kScanBlockSize; element < (block+1)*kScanBlockSize && element < num_elements; element++) {
                        uint64_t idx = element/kBucketSize;
                        int bucket = int(element%kBucketSize);
                        const TBEntry entry = tb_cur_depth[idx][bucket];
                        if (entry.lo == kEmptyTBEntry.lo) {
                            continue;
                        }
                        State state = UnpackState(entry.lo, entry.hi);
                        uint64_t corner_heuristic = corner::GetHeuristic(state.corner_slot, state.corner_sym);
                        for (uint8_t rot = 0; rot < kNumRot; rot++) {
                            if (((corner_heuristic >> (8+2*rot)) & 3) == 3) { // illegal rotation
                                continue;
                            }
                            State next_state = state;
                            corner::Rotate(next_state.corner_slot, next_state.corner_sym, rot);
                            joint::RotatePairs(next_state, rot);
                            if (TablebaseContains(tb_prev_depth, next_state) || TablebaseContains(tb_cur_depth, next_state)) {
                                continue;
                            }
                            candidates.push_back(next_state);
                        }
                    }
                }
            });
        }
    }

    // sequential inserts; the next candidate's buckets are prefetched
    uint64_t next_tb_size = tb_next_depth.size()>>1;
    auto prefetch_candidate = [&](const State& state) {
        uint64_t lo = PackStateLow(state);
        uint64_t hi = PackStateHigh(state);
        __builtin_prefetch(&tb_next_depth[StateHash1(lo, hi) % next_tb_size][0], 1, 1);
        __builtin_prefetch(&tb_next_depth[(StateHash2(lo, hi) % next_tb_size) + next_tb_size][0], 1, 1);
    };
    for (const std::vector<State>& candidates : block_candidates) {
        for (size_t i = 0; i < candidates.size(); i++) {
            if (i+1 < candidates.size()) {
                prefetch_candidate(candidates[i+1]);
            }
            if (TablebaseInsert(tb_next_depth, candidates[i], gen)) {
                next_tb_depth_cnt++;
            }
        }
    }
    LOG_EXTRA("Count", next_tb_depth_cnt);
    if (next_tb_depth_cnt != next_size) {
        LOG_CRITICAL("not correct tablebase count");
    }
}


void Init() {
    std::mt19937 gen(0);
    tablebase_depths.assign(Settings::GetTBDepth() + 1, {});
    // init tb_depth 0
    InitTablebaseEmpty(1, tablebase_depths[0]);
    TablebaseInsert(tablebase_depths[0], kSolvedState, gen);

    Tablebase empty_tablebase;
    InitTablebaseEmpty(0, empty_tablebase);

    for (int tb_depth = 1; tb_depth <= Settings::GetTBDepth(); tb_depth++) {
        LoadOrGenerate("[3/3] Tablebase " + std::to_string(tb_depth) + "/" +
                       std::to_string(Settings::GetTBDepth()),
                       [&](){GenerateDepth(
            (tb_depth == 1 ? empty_tablebase : tablebase_depths[tb_depth-2]),
            tablebase_depths[tb_depth-1],
            tablebase_depths[tb_depth],
            kTablebaseExpectedPosCnt[tb_depth], gen);},
                       "tablebase_" + std::to_string(tb_depth) + ".bin",
                       tablebase_depths[tb_depth],
                       std::max(uint64_t(double(kTablebaseExpectedPosCnt[tb_depth])/kLoadFactor/kBucketSize/2), uint64_t(64))*2);
    }
}
}
