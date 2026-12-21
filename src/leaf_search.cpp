#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <thread>
#include <utility>

#include "corner.hpp"
#include "cube.hpp"
#include "duplicate_rotations.hpp"
#include "edge.hpp"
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

    // per dfs level: the next row entry to try (kRowExhausted = the level is
    // done), the rotation made at that level and the joint heuristic frame
    // (restored for free on backtrack - no recomputation needed)
    uint8_t next_entry[17] = {};
    uint8_t done[16] = {};
    joint::Frame frames[17];
    frames[0] = frame;
    int8_t idx = 0;

    // the goal is to search further in the dfs (from the leaf position) and stop if an improvement to the best_depth is not possible any more
    // for each loop cycle it will look at a new position or undo the move it has done during the dfs
    // in contrast to the gpu search the dfs runs to completion (no work splitting and no resumability)
    // the state is the current position of the search after all rotations from the leaf starting position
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

        // no rotation left at this level -> undo the rotation done one level below
        if (next_entry[idx] == kRowExhausted) {
            // the whole dfs is finished
            if (idx == 0) {
                break;
            }
            next_entry[idx] = 0;
            idx--;
            uint8_t back_rotation = GetRevRotation(done[idx]);
            corner::Rotate(state.corner_slot, state.corner_sym, back_rotation);
            edge::Rotate(state.edge_pos, state.edge_sym, state.edge_orient, back_rotation);
            continue;
        }

        // the next child through the joint module's row (the legal rotations
        // only, S' last): the entry provides the corner successor and the
        // real rotation, the frame the joint heuristic
        const uint32_t row_base = joint::row_index[state.corner_slot];
        const uint32_t i = next_entry[idx];
        const joint::RowEntry entry = joint::RowDecode(row_base, state.corner_sym, i);
        next_entry[idx] = entry.conj == kNumRot-1 ? kRowExhausted : uint8_t(i + 1);
        const uint8_t rotation = entry.std_rot;

        if (idx > 0 && DuplicateRotations::IsDuplicate(done[idx-1], rotation)) {
            continue;
        }

        // only edge rotation
        uint32_t prev_edge_pos = state.edge_pos;
        uint16_t prev_edge_orient = state.edge_orient;
        uint8_t prev_edge_sym = state.edge_sym;
        uint32_t prev_corner_slot = state.corner_slot;
        uint8_t prev_corner_sym = state.corner_sym;
        edge::Rotate(state.edge_pos, state.edge_sym, state.edge_orient, rotation);
        state.corner_slot = entry.slot;
        state.corner_sym = entry.sym;

        // the joint heuristic of the child (recovered from this node's frame)
        joint::Frame child_frame;
        joint::FrameUpdate(frames[idx], child_frame, entry.demo_rot, entry.slot, entry.sym);
        uint8_t max_heuristic = joint::MaxHeuristic(child_frame);
        num_positions++;

        if (max_heuristic + idx + 1 + starting_depth >= cur_depth) {
            // not possible to solve the next state with the current depth
            state.edge_pos = prev_edge_pos;
            state.edge_orient = prev_edge_orient;
            state.edge_sym = prev_edge_sym;
            state.corner_slot = prev_corner_slot;
            state.corner_sym = prev_corner_sym;
            continue;
        }

        done[idx] = rotation;
        idx++;
        frames[idx] = child_frame;
        next_entry[idx] = 0;

        // in tablebase -> found a solution
        if (max_heuristic <= tb_depth && tablebase::Contains(state)) {
            // first solution wins
            bool winner = false;
            {
                std::lock_guard<std::mutex> lock(shared_leaf_states.mtx);
                if (!shared_leaf_solution.finished.load(std::memory_order_relaxed)) {
                    shared_leaf_solution.state = state;
                    shared_leaf_solution.finished.store(true, std::memory_order_release);
                    shared_leaf_states.cv.notify_all();
                    winner = true;
                }
            }
            // walk the path backwards and insert every position into the tt for the reconstruction
            if (winner) {
                while (true) {
                    transposition_table::Insert<true>(state, 2*(cur_depth-Settings::GetTBDepth()-1));
                    idx--;
                    cur_depth--;
                    if (idx == -1) {
                        break;
                    }
                    uint8_t back_rotation = GetRevRotation(done[idx]);
                    corner::Rotate(state.corner_slot, state.corner_sym, back_rotation);
                    edge::Rotate(state.edge_pos, state.edge_sym, state.edge_orient, back_rotation);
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
