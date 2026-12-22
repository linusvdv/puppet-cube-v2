#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <thread>
#include <utility>

#include "corner.hpp"
#include "cube.hpp"
#include "duplicate_rotations.hpp"
#include "joint.hpp"
#include "rotation.hpp"
#include "search.hpp"
#include "settings.hpp"
#include "tablebase.hpp"
#include "transposition_table.hpp"


namespace {


// solution check cadence of the dfs (same as the number of positions per gpu kernel call)
constexpr int kNumPosBatchSize = 200;
// sleep time between queue polls when there is no work
constexpr auto kLeafPollInterval = std::chrono::microseconds(100);
// the row cursor value marking an exhausted dfs level
constexpr uint8_t kRowExhausted = 0xFF;


void CpuLeafDFS (State state, joint::Frame frame, uint8_t starting_depth, uint8_t cur_depth,
                 SharedLeafSolution& shared_leaf_solution, SharedLeafStates& shared_leaf_states,
                 uint64_t& num_positions) {
    const uint8_t tb_depth = Settings::GetTBDepth();

    // per dfs level: the node (state + frame - the parent is restored for
    // free from the stack on backtrack, no reverse rotations needed), the
    // next row entry to try (kRowExhausted = the level is done) and the
    // rotation made at that level
    State states[17];
    joint::Frame frames[17];
    uint8_t next_entry[17] = {};
    uint8_t done[16] = {};
    states[0] = state;
    frames[0] = frame;
    int8_t idx = 0;

    // the goal is to search further in the dfs (from the leaf position) and stop if an improvement to the best_depth is not possible any more
    // for each loop cycle it will look at a new position or undo the move it has done during the dfs
    // in contrast to the gpu search the dfs runs to completion (no work splitting and no resumability)
    // states[idx] is the current position of the search after all rotations from the leaf starting position
    int cur_pos_batch = 0;
    while (true) {
        // check with the same cadence as a gpu kernel run if a solution was already found
        if (++cur_pos_batch >= kNumPosBatchSize) {
            cur_pos_batch = 0;
            if (shared_leaf_solution.finished.load(std::memory_order_acquire)) {
                return;
            }
        }

        // not possible with the current tablebase: every state within
        // tb_depth of solved is in the tablebase (and would have completed
        // the search directly), so a state that did not complete needs at
        // least tb_depth+1 more moves for any solution
        if (tb_depth+1 + idx + starting_depth >= cur_depth) {
            next_entry[idx] = kRowExhausted;
        }

        // no rotation left at this level -> backtrack to the parent (on the stack)
        if (next_entry[idx] == kRowExhausted) {
            // the whole dfs is finished
            if (idx == 0) {
                break;
            }
            next_entry[idx] = 0;
            idx--;
            continue;
        }

        // the next child through the joint module's row (the legal rotations
        // only, S' last): the entry provides the corner successor and the
        // real rotation, the frame the joint heuristic
        const uint32_t row_base = joint::row_index[states[idx].corner_slot];
        const uint32_t i = next_entry[idx];
        const joint::RowEntry entry = joint::RowDecode(row_base, states[idx].corner_sym, i);
        next_entry[idx] = entry.conj == kNumRot-1 ? kRowExhausted : uint8_t(i + 1);
        const uint8_t rotation = entry.std_rot;

        if (idx > 0 && DuplicateRotations::IsDuplicate(done[idx-1], rotation)) {
            continue;
        }

        // the child node (a local - a pruned child is simply discarded)
        joint::StateUpdate(states[idx], entry, states[idx+1]);
        num_positions++;
        // the frame update aborts as soon as a value reaches the prune
        // bound (the child cannot survive it) - the max over the surviving
        // values is then below the bound by construction
        const int remaining = int(cur_depth) - int(idx) - 1 - int(starting_depth);
        if (!joint::FrameUpdate(states[idx+1], frames[idx], entry, frames[idx+1],
                                uint8_t(remaining > 0 ? remaining : 0))) {
            continue;
        }
        uint8_t max_heuristic = joint::MaxHeuristic(frames[idx+1]);

        if (max_heuristic + idx + 1 + starting_depth >= cur_depth) {
            // not possible to solve the next state with the current depth
            continue;
        }

        done[idx] = rotation;
        idx++;

        // in tablebase -> found a solution
        if (max_heuristic <= tb_depth && tablebase::Contains(states[idx])) {
            // first solution wins
            bool winner = false;
            {
                std::lock_guard<std::mutex> lock(shared_leaf_states.mtx);
                if (!shared_leaf_solution.finished.load(std::memory_order_relaxed)) {
                    shared_leaf_solution.state = states[idx];
                    shared_leaf_solution.finished.store(true, std::memory_order_release);
                    shared_leaf_states.cv.notify_all();
                    winner = true;
                }
            }
            // walk the path backwards and insert every position into the tt for the reconstruction
            if (winner) {
                uint8_t walk_depth = cur_depth;
                for (int8_t k = idx; k >= 0; k--) {
                    transposition_table::Insert<true>(states[k], 2*(walk_depth-Settings::GetTBDepth()-1));
                    walk_depth--;
                }
            }
            break;
        }
    }
}


}


void CpuLeafManager (SharedSearch& shared_search, SharedLeafStates& shared_leaf_states, SharedLeafSolution& shared_leaf_solution) {
    while (true) {
        shared_search.start_work->arrive_and_wait();
        // stopping of the program
        if (shared_search.finished.load()) {
            break;
        }

        // get data from main thread
        uint8_t solution_depth = shared_leaf_states.depth;

        // resetting everything of the last depth iteration
        uint64_t local_leaf_cnt = 0;
        // the batches are pushed without a cv notification (the gpu leaf managers poll as well)
        // thus the workers poll the queue instead of waiting on the cv
        while (true) {
            if (shared_leaf_solution.finished.load(std::memory_order_acquire)) {
                break;
            }

            LocalBuffer local_buffer;
            {
                std::lock_guard<std::mutex> lock(shared_leaf_states.mtx);
                // get from shared
                if (!shared_leaf_states.shared_ptrs.empty()) {
                    local_buffer = std::move(shared_leaf_states.shared_ptrs.front());
                    shared_leaf_states.shared_ptrs.pop();
                    shared_leaf_states.cv.notify_one();
                }
            }

            if (local_buffer) {
                for (const SearchNode& node : *local_buffer) {
                    if (shared_leaf_solution.finished.load(std::memory_order_acquire)) {
                        break;
                    }
                    CpuLeafDFS(node.state, node.frame, node.depth, solution_depth, shared_leaf_solution, shared_leaf_states, local_leaf_cnt);
                }
                continue;
            }

            // no batches left and the depth is finished
            if (shared_leaf_states.finished_depth.load()) {
                break;
            }

            std::this_thread::sleep_for(kLeafPollInterval);
        }

        // accumulate num_positions
        shared_search.leaf_cnt.fetch_add(local_leaf_cnt);
        // finished
        shared_search.done_work->arrive_and_wait();
    }
}
