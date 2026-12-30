// depth_dist: how the optimal solution depth distributes over the corner
// heuristic - for every corner distance h (0..27) one representative corner
// combo (the smallest slot at distance h with its smallest live sym - slot
// ids are the corner module's bfs discovery order, so the choice is
// deterministic) plus n UNIFORMLY random edge arrangements from its
// compatible space (the edgecov idx space: parity matched permutations,
// even marker sum, N = 12!*2^12/4 - every such position is solvable), each
// solved OPTIMALLY by the exact searcher (SearchManagerCustom - the same
// proof producing search as the cli solver) with an in-tool replay
// verification of every solution.
//
// The question answered: how far the true depth reaches above the corner
// bound as h varies - the empirical shape behind a god's number argument
// (the known depth-31 plateau sits at h = 27; if max(depth | h) falls with
// h, the total maximum is a corner-antipode phenomenon).
//
// Usage:
//   ./build_edge/bin/depth_dist --n 2000 [solver options]
//
// Results APPEND to <root>/edge_coverage/depth_dist/results.tsv and the run
// RESUMES: the per-h sample sequence is a pure function of --seed, a
// restarted run regenerates it and skips the done prefix - a --n 100 test
// run is a strict prefix of the later --n 2000 full run. The derived
// metadata (representatives, combo counts) goes to <out>.meta.tsv;
// tools/depth_dist_plot.py renders the table + the visualization from the
// tsv. Unknown options pass through to the solver (Settings): --tb_depth,
// --tt_size (defaults to 256 here), -t, -l (defaults to warning), --use_cuda,
// --root_path, ...

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

#include <unistd.h>

#include "common.hpp"
#include "corner.hpp"
#include "cube.hpp"
#include "duplicate_rotations.hpp"
#include "info.hpp"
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

namespace {

constexpr int kMaxCornerH = 27;
// the campaign's reference corner state (edge_cov's default X): distance 27,
// corner permutation parity 1 - validates the parity computation
constexpr uint32_t kRefSlot = 1922819;

struct Args {
    uint64_t n = 2000;
    uint64_t seed = 0x5EEDC0DEULL;
    int h_from = 0;
    int h_to = kMaxCornerH;
    std::string out_path;  // "" = <root>/edge_coverage/depth_dist/results.tsv
};

double NowSec() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}


void PrintHelp() {
    std::cout <<
        "depth_dist: optimal depth of uniformly sampled positions per corner heuristic\n"
        "\n"
        "  --n <count>        samples per corner distance h (default 2000)\n"
        "  --seed <v>         the sample sequence seed (default 0x5EEDC0DE)\n"
        "  --h_from <h>       first corner distance to sample (default 0)\n"
        "  --h_to <h>         last corner distance to sample (default 27)\n"
        "  --out <file>       results tsv (default\n"
        "                     <root>/edge_coverage/depth_dist/results.tsv;\n"
        "                     appends + resumes)\n"
        "\n"
        "everything else passes through to the solver (Settings): --tb_depth\n"
        "(defaults to the deepest tablebase on disk), --tt_size (defaults to\n"
        "256 here), -t, -l (defaults to warning), --use_cuda, --root_path, ...\n"
        "\n"
        "the representative for each h is the smallest slot at corner distance\n"
        "h with its smallest live sym (deterministic); the edge arrangements are\n"
        "uniform over the compatible space of that combo.\n";
}


bool ParseUint64(const char* text, uint64_t& out) {
    try {
        out = std::stoull(text);
        return true;
    } catch (...) {
        return false;
    }
}


bool ParseInt(const char* text, int& out) {
    try {
        out = std::stoi(text);
        return true;
    } catch (...) {
        return false;
    }
}


// decodes idx into the full solver state: the corner part is the rep, the
// edges come from the decoded (slot, marker) of every piece, packed into
// the 6 probe pair cfgs (mirrors search_unhit.cpp / solve_tail.cpp)
State StateFromEdges(const uint8_t e[edgecov::kNumEdges], uint32_t x_slot,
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


State StateOfIdx(uint64_t idx, uint32_t x_slot, uint8_t x_sym,
                 uint32_t parity_x) {
    uint8_t e[edgecov::kNumEdges];
    if (!edgecov::DecodeEdges(idx, parity_x, e)) {
        LOG_CRITICAL("idx", idx, "does not decode");
    }
    return StateFromEdges(e, x_slot, x_sym);
}


struct Row {
    uint64_t i;
    uint64_t idx;
    unsigned depth;
    unsigned njh;
    int ok;
    double secs;
};

using RowKey = std::tuple<int, uint32_t, uint8_t>;
using RowMap = std::map<RowKey, std::vector<Row>>;

RowMap LoadResults(const std::string& path, uint64_t& file_seed,
                   bool& seed_seen) {
    RowMap rows;
    std::FILE* in = std::fopen(path.c_str(), "r");
    if (!in) {
        return rows;
    }
    char line[512];
    while (std::fgets(line, sizeof(line), in)) {
        if (line[0] == '#') {
            unsigned long long v = 0;
            if (std::sscanf(line, "# depth_dist - seed %llu", &v) == 1) {
                file_seed = v;
                seed_seen = true;
            }
            continue;
        }
        int h, ok;
        unsigned slot, sym, i, depth, njh, mlen;
        unsigned long long idx;
        double secs;
        if (std::sscanf(line, "%d %u %u %u %llu %u %u %u %d %lf", &h, &slot,
                        &sym, &i, &idx, &depth, &njh, &mlen, &ok,
                        &secs) == 10) {
            rows[{h, slot, uint8_t(sym)}].push_back(
                {i, idx, depth, njh, ok, secs});
        }
    }
    std::fclose(in);
    return rows;
}

}  // namespace


int main(int argc, char* argv[]) {
    Args args;
    std::vector<std::string> solver_args;

    for (int i = 1; i < argc; i++) {
        const std::string opt = argv[i];
        auto need_value = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing argument for %s\n", name);
                std::exit(1);
            }
            return argv[++i];
        };
        if (opt == "-h" || opt == "--help") {
            PrintHelp();
            return 0;
        } else if (opt == "--n") {
            if (!ParseUint64(need_value("--n"), args.n) || args.n < 1) {
                std::fprintf(stderr, "bad --n\n");
                return 1;
            }
        } else if (opt == "--seed") {
            if (!ParseUint64(need_value("--seed"), args.seed)) {
                std::fprintf(stderr, "bad --seed\n");
                return 1;
            }
        } else if (opt == "--h_from") {
            int v = 0;
            if (!ParseInt(need_value("--h_from"), v) || v < 0 ||
                v > kMaxCornerH) {
                std::fprintf(stderr, "bad --h_from (0..27)\n");
                return 1;
            }
            args.h_from = v;
        } else if (opt == "--h_to") {
            int v = 0;
            if (!ParseInt(need_value("--h_to"), v) || v < 0 ||
                v > kMaxCornerH) {
                std::fprintf(stderr, "bad --h_to (0..27)\n");
                return 1;
            }
            args.h_to = v;
        } else if (opt == "--out") {
            args.out_path = need_value("--out");
        } else {
            solver_args.push_back(opt);
        }
    }
    if (args.h_from > args.h_to) {
        std::fprintf(stderr, "--h_from must be <= --h_to\n");
        return 1;
    }

    // ==================== the solver init (main.cpp's sequence) ====================
    // tool defaults: a quiet logger and a mid-size tt (the deep-solve
    // reconstruction wants headroom over the 64 MB marathon default; 256 MB
    // keeps the per-solve clear at ~20 ms)
    {
        bool has_log = false;
        bool has_tt = false;
        for (const std::string& a : solver_args) {
            has_log |= a == "-l";
            has_tt |= a == "--tt_size";
        }
        if (!has_log) {
            solver_args.push_back("-l");
            solver_args.push_back("warning");
        }
        if (!has_tt) {
            solver_args.push_back("--tt_size");
            solver_args.push_back("256");
        }
    }
    {
        std::vector<char*> solver_argv;
        solver_argv.push_back(argv[0]);
        for (std::string& a : solver_args) {
            solver_argv.push_back(a.data());
        }
        optind = 0;
        Settings(int(solver_argv.size()), solver_argv.data());
    }
    // use the deepest tablebase that already exists on disk (a missing one
    // would be regenerated at startup - expensive at depth 8)
    {
        bool has_tb = false;
        for (const std::string& a : solver_args) {
            has_tb |= a == "--tb_depth";
        }
        if (!has_tb && std::filesystem::exists(GetFilePath("tablebase_8.bin"))) {
            Settings::SetTBDepth(8);
        }
    }
    FixAllocatorThreshold();

    if (Settings::GetHardwareInfo()) {
        GetHostInfo();
    }
#ifdef USE_CUDA
    if (Settings::GetHardwareInfo() && Settings::UseCuda()) {
        GetDeviceInfo();
    }
#endif
    if (!std::filesystem::exists(GetFilePath(""))) {
        if (!std::filesystem::create_directories(GetFilePath(""))) {
            LOG_CRITICAL("Failed to create folder for precomputation");
        }
    }
    RotationInit();
    corner::Init();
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
    std::cout << "[depth_dist] solver initialized (tb_depth "
              << int(Settings::GetTBDepth()) << ", tt_size "
              << Settings::GetTTSize() << " MB)" << std::endl;

    // ==================== corner distances from solved (bfs over the combos) ====================
    const double t_bfs = NowSec();
    const uint32_t n_combos = corner::kNumSlots * corner::kNumSym;
    std::vector<uint8_t> dist(n_combos, 0xFF);
    {
        std::vector<uint32_t> frontier{0};
        dist[0] = 0;
        uint64_t visited = 1;
        for (int level = 0; !frontier.empty(); level++) {
            std::vector<uint32_t> next;
            for (uint32_t v : frontier) {
                const uint32_t s0 = v / 6;
                const uint8_t y0 = uint8_t(v % 6);
                for (int r = 0; r < kNumRot; r++) {
                    uint32_t s = s0;
                    uint8_t y = y0;
                    if (!corner::Rotate(s, y, uint8_t(r))) {
                        continue;
                    }
                    const uint32_t u = s * 6 + y;
                    if (dist[u] == 0xFF) {
                        dist[u] = uint8_t(level + 1);
                        visited++;
                        next.push_back(u);
                    }
                }
            }
            frontier = std::move(next);
        }
        if (visited != corner::kExpectedReachable) {
            LOG_CRITICAL("the corner bfs visited", visited, "combos - expected",
                         corner::kExpectedReachable);
        }
    }
    // the bfs distance must BE the production corner heuristic (the pdb is
    // exact on the corner subspace) - check every live combo
    {
        std::atomic<uint64_t> mismatches{0};
        ParallelFor(n_combos, 65536, [&](uint64_t lo, uint64_t hi) {
            uint64_t local = 0;
            for (uint64_t u = lo; u < hi; u++) {
                if (dist[u] == 0xFF) {
                    continue;
                }
                if ((corner::GetHeuristic(uint32_t(u) / 6, uint8_t(u % 6)) &
                     0xFF) != dist[u]) {
                    local++;
                }
            }
            if (local != 0) {
                mismatches.fetch_add(local, std::memory_order_relaxed);
            }
        });
        if (mismatches.load() != 0) {
            LOG_CRITICAL("the bfs distance disagrees with the corner heuristic",
                         "on", mismatches.load(), "combos");
        }
    }
    std::cout << "[depth_dist] corner bfs + heuristic cross check done in "
              << NowSec() - t_bfs << " s" << std::endl;

    // ==================== the representatives ====================
    struct Rep {
        int h;
        uint32_t combo;
        uint32_t slot;
        uint8_t sym;
        uint32_t parity;  // the corner permutation parity (the compatible
                          // edge permutation parity)
        uint64_t combos_at_h;
        uint64_t slots_at_h;
        int live_syms;
    };
    std::vector<Rep> reps;
    {
        std::vector<uint64_t> combos_at(kMaxCornerH + 1, 0);
        std::vector<uint64_t> slots_at(kMaxCornerH + 1, 0);
        std::vector<uint32_t> first_at(kMaxCornerH + 1, 0xFFFFFFFFu);
        std::vector<uint32_t> last_slot(kMaxCornerH + 1, 0xFFFFFFFFu);
        uint32_t cur_slot = 0xFFFFFFFFu;
        uint8_t cur_dist = 0;
        for (uint32_t u = 0; u < n_combos; u++) {
            const uint8_t d = dist[u];
            if (d == 0xFF) {
                continue;
            }
            const uint32_t slot = u / 6;
            if (slot != cur_slot) {
                cur_slot = slot;
                cur_dist = d;
            } else if (d != cur_dist) {
                // the heuristic value is well defined per slot
                LOG_CRITICAL("slot", slot, "has live syms at two distances");
            }
            combos_at[d]++;
            if (slot != last_slot[d]) {
                slots_at[d]++;
                last_slot[d] = slot;
            }
            if (first_at[d] == 0xFFFFFFFFu) {
                first_at[d] = u;
            }
        }
        // the corner permutation parity of a combo: every face move is a
        // 4-cycle on the corners (odd), every slice move even (and the
        // inverse of a face move is a face move) - the face count of any
        // path between solved and the combo mod 2 equals it. Walk from the
        // combo DOWN to solved (a dist-1 successor always exists: the bfs
        // discovered every level-d combo from level d-1, and the inverse
        // move is legal after a legal move)
        const auto parity_of = [&](uint32_t combo) -> uint32_t {
            uint32_t slot = combo / 6;
            uint8_t sym = uint8_t(combo % 6);
            uint32_t face = 0;
            while (slot != 0 || sym != 0) {
                const uint8_t d = dist[slot * 6 + sym];
                bool advanced = false;
                for (int rot = 0; rot < kNumRot; rot++) {
                    uint32_t s = slot;
                    uint8_t y = sym;
                    if (!corner::Rotate(s, y, uint8_t(rot))) {
                        continue;
                    }
                    if (dist[s * 6 + y] == uint8_t(d - 1)) {
                        face += rot < 12 ? 1u : 0u;
                        slot = s;
                        sym = y;
                        advanced = true;
                        break;
                    }
                }
                if (!advanced) {
                    LOG_CRITICAL("the dist descent got stuck - inconsistent bfs table");
                }
            }
            return face & 1u;
        };
        // the campaign's reference combo validates bfs + parity
        if (dist[kRefSlot * 6] != kMaxCornerH || parity_of(kRefSlot * 6) != 1) {
            LOG_CRITICAL("reference combo (", kRefSlot,
                         ", 0) must be at distance 27 with parity 1");
        }
        for (int h = 0; h <= kMaxCornerH; h++) {
            if (first_at[h] == 0xFFFFFFFFu) {
                std::cout << "[depth_dist] h " << h
                          << ": no live combo - skipped" << std::endl;
                continue;
            }
            Rep rep;
            rep.h = h;
            rep.combo = first_at[h];
            rep.slot = rep.combo / 6;
            rep.sym = uint8_t(rep.combo % 6);
            rep.parity = parity_of(rep.combo);
            rep.combos_at_h = combos_at[h];
            rep.slots_at_h = slots_at[h];
            rep.live_syms = 0;
            for (int s = 0; s < 6; s++) {
                rep.live_syms += dist[rep.slot * 6 + s] != 0xFF;
            }
            reps.push_back(rep);
        }
    }

    // ==================== the output files ====================
    const std::string out_path =
        !args.out_path.empty()
            ? args.out_path
            : Settings::GetRootPath() + "edge_coverage/depth_dist/results.tsv";
    {
        std::error_code ec;
        const std::filesystem::path parent =
            std::filesystem::path(out_path).parent_path();
        if (!parent.empty() && !std::filesystem::exists(parent)) {
            std::filesystem::create_directories(parent, ec);
            if (ec) {
                LOG_CRITICAL("cannot create", parent.string());
            }
        }
    }
    {
        const std::string meta_path = out_path + ".meta.tsv";
        std::FILE* meta = std::fopen(meta_path.c_str(), "w");
        if (!meta) {
            LOG_CRITICAL("cannot open", meta_path);
        }
        std::fprintf(meta,
                     "# derived from the corner bfs - deterministic\n"
                     "h\tslot\tsym\tparity\tcombos_at_h\tslots_at_h\tlive_syms\n");
        for (const Rep& rep : reps) {
            std::fprintf(meta, "%d\t%u\t%u\t%u\t%llu\t%llu\t%d\n", rep.h,
                         rep.slot, int(rep.sym), rep.parity,
                         (unsigned long long)rep.combos_at_h,
                         (unsigned long long)rep.slots_at_h, rep.live_syms);
        }
        std::fclose(meta);
    }

    // ==================== resume ====================
    uint64_t file_seed = 0;
    bool seed_seen = false;
    const RowMap existing = LoadResults(out_path, file_seed, seed_seen);
    if (seed_seen && file_seed != args.seed) {
        LOG_CRITICAL("the results file was written with seed", file_seed,
                     "- pass --seed", file_seed, "or a fresh --out");
    }
    auto done_of = [&](const Rep& rep) -> uint64_t {
        const auto it = existing.find({rep.h, rep.slot, rep.sym});
        if (it == existing.end()) {
            return 0;
        }
        uint64_t done = 0;
        for (const Row& row : it->second) {
            if (row.ok == 1) {
                done = std::max(done, row.i + 1);
            }
        }
        return done;
    };

    std::FILE* out = std::fopen(out_path.c_str(), "a");
    if (!out) {
        LOG_CRITICAL("cannot open", out_path);
    }
    std::fprintf(out, "# depth_dist - seed %llu - n %llu - tb_depth %d\n",
                 (unsigned long long)args.seed, (unsigned long long)args.n,
                 int(Settings::GetTBDepth()));
    std::fprintf(out, "# columns: h slot sym sample idx depth njh mlen ok secs\n");
    std::fflush(out);

    // ==================== the sampling + solving ====================
    uint64_t verify_failures = 0;
    const double t_run = NowSec();
    for (const Rep& rep : reps) {
        if (rep.h < args.h_from || rep.h > args.h_to) {
            continue;
        }
        const uint64_t done_n = done_of(rep);
        if (done_n >= args.n) {
            std::cout << "[depth_dist] h " << rep.h << " rep (" << rep.slot
                      << "," << int(rep.sym) << ") - already " << done_n
                      << " samples in " << out_path << ", skipped" << std::endl;
            continue;
        }
        std::cout << "[depth_dist] h " << rep.h << " rep (" << rep.slot << ","
                  << int(rep.sym) << ") parity " << rep.parity << " - "
                  << rep.combos_at_h << " combos at h (" << rep.slots_at_h
                  << " slots, " << rep.live_syms << " live syms) - samples "
                  << done_n << ".." << args.n - 1 << std::endl;
        edgecov::WalkRng rng;
        rng.Init(args.seed, uint64_t(rep.h));
        for (uint64_t skip = 0; skip < done_n; skip++) {
            rng.Next();
        }
        const double t_h = NowSec();
        for (uint64_t i = done_n; i < args.n; i++) {
            const uint64_t idx = rng.Next() % edgecov::kEdgeStates;
            const State state = StateOfIdx(idx, rep.slot, rep.sym, rep.parity);
            const joint::Frame frame = joint::RootFrame(state);
            const uint8_t njh = joint::MaxHeuristic(frame);
            if (njh == 255) {
                LOG_CRITICAL("root frame failed at h", rep.h, "idx", idx,
                             "- unsolvable state?");
            }
            const double t0 = NowSec();
            SearchEvent solution;
            solution.depth = 255;
            SearchManagerCustom(state, [&](const SearchEvent& event) {
                if (event.kind == SearchEventKind::kSolution) {
                    solution = event;
                }
            });
            const double secs = NowSec() - t0;
            if (solution.depth == 255) {
                LOG_CRITICAL("no solution event at h", rep.h, "idx", idx);
            }
            // the replay verification (the search's own one runs at -l extra)
            State replay = state;
            bool ok = true;
            for (uint8_t rot : solution.moves) {
                ok = ok && joint::RotateState(replay, rot);
            }
            ok = ok && replay == kSolvedState;
            if (!ok) {
                verify_failures++;
            }
            std::fprintf(out, "%d\t%u\t%u\t%llu\t%llu\t%u\t%u\t%zu\t%d\t%.3f\n",
                         rep.h, rep.slot, int(rep.sym), (unsigned long long)i,
                         (unsigned long long)idx, unsigned(solution.depth),
                         unsigned(njh), solution.moves.size(), ok ? 1 : 0,
                         secs);
            std::fflush(out);
            std::cout << "[h " << rep.h << " " << i + 1 << "/" << args.n
                      << "] depth " << unsigned(solution.depth) << " njh "
                      << unsigned(njh) << " idx " << idx << " " << secs << " s"
                      << (ok ? "" : "  *** REPLAY FAILED ***") << std::endl;
        }
        std::cout << "[depth_dist] h " << rep.h << " done in "
                  << NowSec() - t_h << " s (" << args.n - done_n
                  << " solves)" << std::endl;
    }
    std::fclose(out);

    // ==================== the summary (everything in the file for the reps) ====================
    uint64_t file_seed2 = 0;
    bool seed_seen2 = false;
    const RowMap final_rows = LoadResults(out_path, file_seed2, seed_seen2);
    std::cout << "[depth_dist] ===== summary (all samples in " << out_path
              << " =====" << std::endl;
    std::cout << "h    rep           n      min  med  mean  max  max-h  s/solve"
              << std::endl;
    for (const Rep& rep : reps) {
        const auto it = final_rows.find({rep.h, rep.slot, rep.sym});
        if (it == final_rows.end()) {
            continue;
        }
        // dedupe by sample index, keep the last occurrence
        std::map<uint64_t, Row> by_i;
        for (const Row& row : it->second) {
            if (row.ok == 1) {
                by_i[row.i] = row;
            }
        }
        if (by_i.empty()) {
            continue;
        }
        std::vector<unsigned> depths;
        double secs_sum = 0;
        for (const auto& [i, row] : by_i) {
            depths.push_back(row.depth);
            secs_sum += row.secs;
        }
        std::sort(depths.begin(), depths.end());
        const size_t n = depths.size();
        const unsigned med =
            n % 2 != 0 ? depths[n / 2]
                       : unsigned(std::lround((depths[n / 2 - 1] +
                                               double(depths[n / 2])) / 2.0));
        std::printf("%-4d (%u,%d)    %-6llu %-5u %-4u %-5.1f %-4u %-5d %.3f\n",
                    rep.h, rep.slot, int(rep.sym), (unsigned long long)n,
                    depths.front(), med,
                    std::accumulate(depths.begin(), depths.end(), 0.0) / n,
                    depths.back(), int(depths.back()) - rep.h,
                    secs_sum / n);
    }
    std::cout << "[depth_dist] total " << NowSec() - t_run << " s - replay "
              << "failures: " << verify_failures << std::endl;
    return verify_failures == 0 ? 0 : 1;
}
