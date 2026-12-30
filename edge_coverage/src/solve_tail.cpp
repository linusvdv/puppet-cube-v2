#include "solve_tail.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include "common.hpp"
#include "corner.hpp"
#include "cube.hpp"
#include "duplicate_rotations.hpp"
#include "joint.hpp"
#include "logger.hpp"
#include "rotation.hpp"
#include "search.hpp"
#include "settings.hpp"
#include "tablebase.hpp"
#include "transposition_table.hpp"
#include "utils.hpp"
#ifdef USE_CUDA
#include "corner_bridge.hpp"
#include "info_bridge.hpp"
#include "joint_bridge.hpp"
#include "leaf_search_bridge.hpp"
#include "tablebase_bridge.hpp"
#endif

namespace edgecov {

namespace {

double NowSec() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}


// decodes idx into the full solver state: the corner part is X, the edges
// come from the decoded (slot, marker) of every piece, packed into the 6
// probe pair cfgs (mirrors search_unhit.cpp)
State StateFromEdges(const uint8_t e[kNumEdges], uint32_t x_slot,
                     uint8_t x_sym) {
    State state;
    state.corner_slot = x_slot;
    state.corner_sym = x_sym;
    for (int j = 0; j < kNumProbes; j++) {
        const int a = kProbes[j].first;
        const int b = kProbes[j].second;
        state.pairs[j] = PackPair(e[a] >> 1, e[a] & 1, e[b] >> 1, e[b] & 1);
    }
    return state;
}

State StateOfIdx(uint64_t idx, uint32_t x_slot, uint8_t x_sym, uint32_t parity_x) {
    uint8_t e[kNumEdges];
    if (!DecodeEdges(idx, parity_x, e)) {
        LOG_CRITICAL("tail idx", idx, "does not decode");
    }
    return StateFromEdges(e, x_slot, x_sym);
}

}  // namespace


TailResult RunSolveTail(const Prep& prep, int walk_len, int region_div,
                        const std::vector<uint64_t>& unhit,
                        const std::vector<std::string>& solver_args,
                        const char* argv0, const std::string& out_path,
                        bool tail_self, bool tail_complete) {
    TailResult result;
    const double t0 = NowSec();
    if (unhit.empty()) {
        return result;
    }

    // ==================== the solver init (in-process) ====================
    // a synthetic Settings from the passthrough options (the puppetpy
    // pattern: reset getopt, construct, init the pieces edge_cov has not
    // done at startup - RotationInit + corner::Init already ran)
    {
        std::vector<std::string> args = solver_args;
        bool has_tt_size = false;
        for (const std::string& a : args) {
            has_tt_size |= a == "--tt_size";
        }
        if (!has_tt_size) {
            // deep candidate solves want a big tt (a small one can evict
            // the solution path and OOM the reconstruction)
            args.push_back("--tt_size");
            args.push_back("2000");
        }
        std::vector<char*> argv;
        argv.push_back(const_cast<char*>(argv0));
        for (std::string& a : args) {
            argv.push_back(a.data());
        }
        optind = 0;
        Settings(int(argv.size()), argv.data());
    }
    FixAllocatorThreshold();
    joint::Init();
    tablebase::Init();
    DuplicateRotations::Initialize();
#ifdef USE_CUDA
    if (Settings::UseCuda()) {
        corner::UploadPrecomputationToDevice();
        joint::UploadPrecomputationToDevice();
        tablebase::UploadPrecomputationToDevice();
    }
#endif
    transposition_table::Init();
#ifdef USE_CUDA
    if (Settings::UseCuda()) {
        CudaConstMemInitialize();
    }
#endif
    LOG_INFO("solve tail: solver initialized in", NowSec() - t0, "s");

    std::FILE* out_file = nullptr;
    if (!out_path.empty()) {
        out_file = std::fopen(out_path.c_str(), "a");
        if (!out_file) {
            LOG_CRITICAL("cannot open --out", out_path);
        }
    }

    // the per-state solve + report
    const auto SolveState = [&](const State& state, const std::string& prefix) {
        SearchEvent solution;
        solution.depth = 255;
        SearchManagerCustom(state, [&](const SearchEvent& event) {
            if (event.kind == SearchEventKind::kSolution) {
                solution = event;
            }
        });
        if (solution.depth == 255) {
            LOG_CRITICAL("no solution event - the state is not solvable "
                         "(a decode bug)");
        }
        result.histogram[solution.depth < 64 ? solution.depth : 63]++;
        result.solved++;
        result.max_depth = std::max(result.max_depth, int(solution.depth));
        std::string moves;
        for (uint8_t rot : solution.moves) {
            moves += idx_to_rot_rep[rot].name;
            moves += ' ';
        }
        std::string state_str = std::to_string(state.corner_slot) + "," +
                                std::to_string(state.corner_sym);
        for (int j = 0; j < kNumProbes; j++) {
            state_str += "," + std::to_string(state.pairs[j]);
        }
        const char* flag =
            solution.depth >= 32 ? "  *** NEW DEPTH RECORD ***" : "";
        const std::string line = prefix + "depth " +
                                  std::to_string(solution.depth) + " state " +
                                  state_str + " moves " + moves + flag;
        std::cout << line << std::endl;
        if (out_file) {
            std::fprintf(out_file, "%s\n", line.c_str());
            std::fflush(out_file);
        }
    };

    if (prep.dist_solved >= 27 || 31 - walk_len <= 0 || tail_self) {
        // ==================== direct / self mode ====================
        // the unhit are states of X's own slot, solved as-is. On a hub run
        // (--solve_tail_self) this PROVES X's own corner state: witnessed
        // (<= walk_len) + solved tail. A solved depth d' closes the images
        // at corner states within L <= 31 - d' moves of X (the image is
        // path + solution, length L + d') - farther targets keep those
        // images unclosed (the hub-mode derivation is the complete variant
        // for them).
        LOG_INFO("solve tail:", tail_self ? "SELF" : "DIRECT", "-",
                 unhit.size(), "unhit states of X = (", prep.x_slot, ",",
                 int(prep.x_sym), ")");
        for (uint64_t idx : unhit) {
            SolveState(StateOfIdx(idx, prep.x_slot, prep.x_sym, prep.parity_x),
                       "idx " + std::to_string(idx) + " ");
        }
        result.candidates = unhit.size();
        if (tail_self && prep.dist_solved < 27 && result.max_depth >= 0) {
            // what the tail proves, precisely: X's own slot is closed, and
            // the images are closed up to level 31 - max_depth. Count the
            // d27 combos per level around X for the closure report.
            const int reach = 31 - walk_len;
            const uint32_t n_combos = corner::kNumSlots * corner::kNumSym;
            std::vector<uint8_t> cdist(n_combos, 0xFF);
            {
                std::vector<uint32_t> frontier{0};
                cdist[0] = 0;
                for (int level = 0; !frontier.empty(); level++) {
                    std::vector<uint32_t> next;
                    for (uint32_t v : frontier) {
                        for (int r = 0; r < 18; r++) {
                            uint32_t s = v / 6;
                            uint8_t y = uint8_t(v % 6);
                            if (!corner::Rotate(s, y, uint8_t(r))) {
                                continue;
                            }
                            const uint32_t u = s * 6 + y;
                            if (cdist[u] == 0xFF) {
                                cdist[u] = uint8_t(level + 1);
                                next.push_back(u);
                            }
                        }
                    }
                    frontier = std::move(next);
                }
            }
            const int closed_level = std::min(reach, 31 - result.max_depth);
            std::vector<uint64_t> per_level(reach + 1, 0);
            std::vector<std::set<uint32_t>> per_level_slots(reach + 1);
            {
                std::vector<uint32_t> frontier{prep.x_slot * 6 + prep.x_sym};
                std::set<uint32_t> seen{frontier.front()};
                for (int level = 0; level < reach && !frontier.empty();
                     level++) {
                    std::vector<uint32_t> next;
                    for (uint32_t v : frontier) {
                        for (int r = 0; r < 18; r++) {
                            uint32_t s = v / 6;
                            uint8_t y = uint8_t(v % 6);
                            if (!corner::Rotate(s, y, uint8_t(r))) {
                                continue;
                            }
                            const uint32_t u = s * 6 + y;
                            if (seen.insert(u).second) {
                                next.push_back(u);
                                if (cdist[u] == 27) {
                                    per_level[level + 1]++;
                                    per_level_slots[level + 1].insert(u / 6);
                                }
                            }
                        }
                    }
                    frontier = std::move(next);
                }
            }
            std::cout << "[solve_tail] SELF mode: X = (" << prep.x_slot << ","
                      << int(prep.x_sym) << ") at corner distance "
                      << prep.dist_solved << " - ";
            if (tail_complete) {
                std::cout << "X's own slot is CLOSED: "
                          << "every compatible state is witnessed (<= "
                          << walk_len << ") or solved (max depth "
                          << result.max_depth << ")";
            } else {
                std::cout << "SUBSET (not all unhit solved) - max solved "
                             "depth "
                          << result.max_depth
                          << "; the slot is closed only if these are all "
                             "the unhit";
            }
            std::cout << std::endl;
            std::cout << "[solve_tail] the solved tail closes the images at "
                      << "corner states within L <= 31 - max_depth = "
                      << closed_level << " moves of X; d27 combos per level:";
            for (int l = 1; l <= reach; l++) {
                std::cout << " L" << l << ": " << per_level[l] << " ("
                          << per_level_slots[l].size() << " slots)";
                if (l > closed_level) {
                    std::cout << " [images of the " << unhit.size()
                              << " tail states NOT closed]";
                }
            }
            std::cout << std::endl;
        }
    } else {
        // ==================== hub mode (mirrors search_unhit.cpp) ====================
        // every unhit hub state maps through each legal corner path of
        // length <= 31 - walk_len to a candidate of the distance-27 state
        // the path reaches
        if (region_div != 1) {
            LOG_WARNING("solve tail: hub derivation on region 1/", region_div,
                        "- only the image of that region is derived (full",
                        " proofs need --region_div 1)");
        }

        // 1. corner distances from solved (BFS - also fixes the 27 level)
        const uint32_t n_combos = corner::kNumSlots * corner::kNumSym;
        std::vector<uint8_t> cdist(n_combos, 0xFF);
        {
            std::vector<uint32_t> frontier{0};
            cdist[0] = 0;
            for (int level = 0; !frontier.empty(); level++) {
                std::vector<uint32_t> next;
                for (uint32_t v : frontier) {
                    for (int r = 0; r < 18; r++) {
                        uint32_t s = v / 6;
                        uint8_t y = uint8_t(v % 6);
                        if (!corner::Rotate(s, y, uint8_t(r))) {
                            continue;
                        }
                        const uint32_t u = s * 6 + y;
                        if (cdist[u] == 0xFF) {
                            cdist[u] = uint8_t(level + 1);
                            next.push_back(u);
                        }
                    }
                }
                frontier = std::move(next);
            }
        }
        const uint32_t hub_combo = prep.x_slot * 6 + prep.x_sym;
        const int hub_dist = cdist[hub_combo];
        if (hub_dist == 0xFF) {
            LOG_CRITICAL("hub corner state", prep.x_slot, int(prep.x_sym),
                         "is not reachable");
        }
        if (hub_dist != prep.dist_solved) {
            LOG_CRITICAL("hub corner distance mismatch:", hub_dist, "vs the",
                         "prep's", prep.dist_solved);
        }
        const int reach = int(31 - walk_len);
        if (reach < 1 || reach > 6) {
            LOG_CRITICAL("hub reach", reach,
                         "out of range [1, 6] (walk_len", walk_len,
                         ", hub corner distance", hub_dist, ")");
        }
        LOG_INFO("solve tail: HUB - corner distance", hub_dist, "- walk_len",
                 walk_len, "- reach", reach);

        // 2. enumerate the corner paths (DFS up to reach; every path ending
        // at a distance-27 state is a derivation)
        struct HubPath {
            std::vector<uint8_t> moves;
        };
        struct HubTarget {
            uint32_t slot;
            uint8_t sym;
            std::vector<HubPath> paths;
        };
        std::map<uint64_t, HubTarget> targets;
        {
            std::vector<uint8_t> path;
            std::function<void(uint32_t, uint8_t, int)> dfs =
                [&](uint32_t slot, uint8_t sym, int depth) {
                    if (!path.empty() &&
                        cdist[uint64_t(slot) * 6 + sym] == 27) {
                        HubTarget& t = targets[uint64_t(slot) * 6 + sym];
                        t.slot = slot;
                        t.sym = sym;
                        if (t.paths.size() < 256) {
                            HubPath hp;
                            hp.moves = path;
                            t.paths.push_back(std::move(hp));
                        }
                    }
                    if (depth >= reach) {
                        return;
                    }
                    for (int r = 0; r < 18; r++) {
                        uint32_t s = slot;
                        uint8_t y = sym;
                        if (!corner::Rotate(s, y, uint8_t(r))) {
                            continue;
                        }
                        path.push_back(uint8_t(r));
                        dfs(s, y, depth + 1);
                        path.pop_back();
                    }
                };
            dfs(prep.x_slot, prep.x_sym, 0);
        }
        if (targets.empty()) {
            LOG_CRITICAL("no distance-27 corner state within reach", reach,
                         "of the hub - not a usable hub");
        }
        {
            uint64_t total_paths = 0;
            for (const auto& [combo, t] : targets) {
                total_paths += t.paths.size();
            }
            LOG_INFO("solve tail:", targets.size(), "target 27-states,",
                     total_paths, "derivation paths");
        }

        // 3. derive + dedup + solve. The candidate set is the union over
        // ALL (target, path) pairs - a superset of edge_search's filtered
        // set (see the header), complete for the proof.
        auto ApplyMoves = [&](const uint8_t in[12],
                              const std::vector<uint8_t>& moves,
                              uint8_t out[12]) {
            for (int i = 0; i < 12; i++) {
                out[i] = in[i];
            }
            for (uint8_t r : moves) {
                for (int i = 0; i < 12; i++) {
                    out[i] = em[r][out[i]];
                }
            }
        };
        std::set<std::pair<uint64_t, uint64_t>> seen;  // (target combo, idx2)
        uint64_t cross_checked = 0;
        for (uint64_t idx : unhit) {
            uint8_t e[12];
            if (!DecodeEdges(idx, prep.parity_x, e)) {
                LOG_CRITICAL("tail idx", idx, "does not decode");
            }
            for (const auto& [combo, t] : targets) {
                // face moves flip both the corner and the edge permutation
                // parity - track it through every path's face count
                for (const HubPath& hp : t.paths) {
                    uint32_t face = 0;
                    for (uint8_t r : hp.moves) {
                        face += (r < 12) ? 1u : 0u;
                    }
                    const uint32_t want_parity = prep.parity_x ^ (face & 1u);
                    uint8_t e2[12];
                    ApplyMoves(e, hp.moves, e2);
                    uint32_t p2 = 0;
                    const uint64_t idx2 = EncodeEdges(e2, &p2);
                    if (p2 != want_parity) {
                        LOG_CRITICAL("derivation parity mismatch at idx", idx);
                    }
                    if (!seen.insert({combo, idx2}).second) {
                        continue;  // another path already derives it
                    }
                    result.candidates++;
                    // the derivation cross check (the first candidates):
                    // the solver's OWN full-state move semantics must agree
                    // with the em-based edge mapping + the corner successor
                    if (cross_checked < 100) {
                        State via_state = StateFromEdges(e, prep.x_slot, prep.x_sym);
                        for (uint8_t r : hp.moves) {
                            joint::RotateState(via_state, r);
                        }
                        const State derived = StateFromEdges(e2, t.slot, t.sym);
                        if (via_state.corner_slot != derived.corner_slot ||
                            via_state.corner_sym != derived.corner_sym ||
                            std::memcmp(via_state.pairs, derived.pairs,
                                        sizeof(derived.pairs)) != 0) {
                            LOG_CRITICAL("derivation cross check failed at idx",
                                         idx);
                        }
                        cross_checked++;
                    }
                    SolveState(StateFromEdges(e2, t.slot, t.sym),
                               "target " + std::to_string(t.slot) + "," +
                                   std::to_string(t.sym) + " idx " +
                                   std::to_string(idx2) + " ");
                }
            }
        }
    }

    const double elapsed = NowSec() - t0;
    std::cout << "[solve_tail] done: " << result.solved << " solved ("
              << result.candidates << " candidates) in " << elapsed << " s ("
              << result.solved / std::max(elapsed, 1e-9) << " positions/s)"
              << std::endl;
    for (int d = 0; d < 64; d++) {
        if (result.histogram[d] != 0) {
            std::cout << "[solve_tail] depth " << d << ": "
                      << result.histogram[d] << std::endl;
        }
    }
    if (result.max_depth >= 32) {
        std::cout << "[solve_tail] *** NEW DEPTH RECORD: " << result.max_depth
                  << " ***" << std::endl;
    }
    if (out_file) {
        std::fclose(out_file);
    }
    return result;
}

}  // namespace edgecov
