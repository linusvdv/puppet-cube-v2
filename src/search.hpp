#pragma once
#include <parallel_hashmap/phmap.h>
#ifdef __EMSCRIPTEN__
#include "emscripten_barrier.hpp"
using SearchBarrier = ems::Barrier;
#else
#include <barrier>
using SearchBarrier = std::barrier<>;
#endif
#include <condition_variable>
#include <functional>
#include <optional>
#include <queue>
#include <cstdint>

#include "cube.hpp"
#include "joint.hpp"


// one node flowing through the search: the compact state, the joint
// heuristic frame and the depth. The frame is a pure function of the state
// (carried because the mod 3 storage can only recover exact values from the
// parent's) - which is also why it never enters the transposition table:
// two paths reaching the same state have the same frame.
struct SearchNode {
    State state;
    joint::Frame frame;
    uint8_t depth;
};


struct SharedLeafStates {
    std::queue<std::shared_ptr<std::vector<SearchNode>>> shared_ptrs;
    std::atomic<bool> finished_depth = false;
    std::mutex mtx;
    std::condition_variable cv;
    uint8_t depth;
    int scramble_idx;
};


struct SharedLeafSolution {
    std::atomic<bool> finished{false};
    State state;
};


struct SharedSearch {
    std::atomic<bool> finished{false};

    std::optional<SearchBarrier> start_work;
    std::optional<SearchBarrier> done_work;

    std::atomic<uint64_t> leaf_cnt{0};
};


using LocalBuffer = std::shared_ptr<std::vector<SearchNode>>;


void CpuLeafManager (SharedSearch& shared_search, SharedLeafStates& shared_leaf_states, SharedLeafSolution& shared_leaf_solution);


// events to visualize the search from outside of the search (gui)
enum class SearchEventKind : uint8_t { kScramble, kSolution };

struct SearchEvent {
    SearchEventKind kind;
    size_t run_idx;
    uint8_t depth; // depth of the solution (0 for scramble events)
    std::vector<uint8_t> moves;
};

using SearchEventCallback = std::function<void(const SearchEvent&)>;


// set by the web binding only (nullptr in native builds): called after
// each completed IDA* iteration that found no solution, with the run
// index, the exhausted depth and the cumulative number of searched
// positions - lets the ui report search progress
using SearchIterationHook = void (*)(size_t run_idx, uint8_t depth, uint64_t positions);
extern SearchIterationHook search_iteration_hook;


void SearchManager(const SearchEventCallback& event_callback = nullptr,
                   size_t run_offset = 0);
void SearchManagerCustom(const State& state, const joint::Frame& start_frame,
                         const SearchEventCallback& event_callback = nullptr);
