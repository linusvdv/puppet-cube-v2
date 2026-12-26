// edge_search: optimally solves the first n UNHIT positions of an
// edge_cov bitmap (--dump_bitmap). The unhit states of a 31-move-walk
// bitmap are the depth-32 candidates: a position with optimal depth >= 32
// has no <= 31 move path and can only ever appear as an unset bit.
//
// The positions are the lowest idx values with bit 0, decoded back into
// the full state (corner X + the edge arrangement the idx encodes) and
// solved with the exact solver (SearchManagerCustom - the same optimal,
// proof-producing search as the cli solver, including the replay
// verification at log level >= extra).
//
// Usage:
//   ./build_edge/bin/edge_search --bitmap <file> --n 10000 [solver options]
//
// --n -1 means "all of them" (runs until the bitmap ends). Unknown options
// pass through to the solver's Settings (--tb_depth, --tt_size, -t, -l,
// --use_cuda, --root_path, ...). --tt_size defaults to 2000 unless given
// (the deep-marathon profile: small tts can evict the solution path and
// make the reconstruction OOM on rare deep solves).

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "common.hpp"
#include "corner.hpp"
#include "duplicate_rotations.hpp"
#include "info.hpp"
#include "joint.hpp"
#include "logger.hpp"
#include "prep.hpp"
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

struct Args {
    std::string bitmap_path;
    int64_t n = -1;  // -1 = all
    uint32_t x_slot = edgecov::kDefaultXSlot;
    uint8_t x_sym = edgecov::kDefaultXSym;
    int region_div = 8;
    uint64_t skip = 0;  // skip the first s unhit positions (resume aid)
    uint64_t random_count = 0;  // solve a uniform RANDOM sample of this size
    bool count_only = false;  // just count/verify the unhit, solve nothing
    std::string out_path;
};


void PrintHelp() {
    std::cout <<
        "edge_search: optimal solves of the first n unhit bitmap positions\n"
        "\n"
        "  --bitmap <file>    the raw bitmap from edge_cov --dump_bitmap\n"
        "  --n <count>        the first n unhit positions (-1 = all)\n"
        "  --skip <count>     skip the first s unhit positions (resume aid)\n"
        "  --random <count>   solve a uniform RANDOM sample of the unhit\n"
        "                     positions instead of the first n (the low index\n"
        "                     range is structurally special - review point)\n"
        "  --count_only       just count the unhit positions (no solver init,\n"
        "                     no solves) - verify a bitmap against the run's\n"
        "                     distinct counter before a long search\n"
        "  --x_slot <n>       the corner slot of X the bitmap was sampled with\n"
        "  --x_sym <n>        the corner sym of X\n"
        "  --region_div <d>   the bitmap's region fraction (default 8)\n"
        "  --out <file>       append the result lines to this file\n"
        "\n"
        "everything else passes through to the solver (Settings): --tb_depth,\n"
        "--tt_size (defaults to 2000 here), -t, -l, --use_cuda, --root_path, ...\n";
}


bool ParseUint64(const char* text, uint64_t& out) {
    try {
        out = std::stoull(text);
        return true;
    } catch (...) {
        return false;
    }
}


// decodes idx into the full solver state: the corner part is X, the edges
// come from the decoded (slot, marker) of every piece, packed into the 6
// probe pair cfgs (the same packing the walker's encode was built on)
State StateOfIdx(uint64_t idx, uint32_t x_slot, uint8_t x_sym, uint32_t parity_x) {
    uint8_t e[edgecov::kNumEdges];
    if (!edgecov::DecodeEdges(idx, parity_x, e)) {
        LOG_CRITICAL("idx", idx, "does not decode");
    }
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


// the decode self test: encode(decode(idx)) == idx for the first few and
// for random idx values, and the solved position decodes consistently
void DecodeSelfTest(uint32_t parity_x) {
    uint64_t checked = 0;
    const auto check = [&](uint64_t idx) {
        uint8_t e[edgecov::kNumEdges];
        if (!edgecov::DecodeEdges(idx, parity_x, e)) {
            LOG_CRITICAL("decode self test: idx", idx, "rejected");
        }
        uint32_t parity = 0;
        if (edgecov::EncodeEdges(e, &parity) != idx || parity != parity_x) {
            LOG_CRITICAL("decode self test: round trip failed at idx", idx);
        }
        checked++;
    };
    for (uint64_t idx = 0; idx < 100000; idx++) {
        check(idx);
    }
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (int i = 0; i < 1000000; i++) {
        rng = Mix64(rng + 0x9E3779B97F4A7C15ULL);
        check(rng % edgecov::kEdgeStates);
    }
    // note: the solved edge arrangement itself is NOT in the idx space when
    // parity_x = 1 (the identity permutation is even) - (X, solved edges)
    // is not a solvable position. decode(0) is the parity-x member of the
    // lehmer pair {0, 1}: the (10 11) swap with all markers 0.
    LOG_INFO("decode self test passed:", checked, "round trips");
}


// yields the unhit idx values in ascending order from a raw bitmap file
class UnhitScanner {
public:
    UnhitScanner(const std::string& path, uint64_t region_bits)
        : file_(std::fopen(path.c_str(), "rb")), region_bits_(region_bits) {
        if (!file_) {
            LOG_CRITICAL("cannot open bitmap", path);
        }
    }
    ~UnhitScanner() {
        if (file_) {
            std::fclose(file_);
        }
    }

    // returns false at the end of the bitmap
    bool Next(uint64_t& idx) {
        for (;;) {
            if (zeros_ == 0) {
                if (!NextWord()) {
                    return false;
                }
            }
            const int pos = std::countr_zero(zeros_);
            zeros_ &= zeros_ - 1;
            idx = base_ + uint64_t(pos);
            return true;
        }
    }

private:
    // reads words until one has an unset bit (fully set words are skipped
    // in O(1) - the common case on a dense bitmap)
    bool NextWord() {
        for (;;) {
            if (words_read_ * 64 >= region_bits_) {
                return false;
            }
            uint64_t word = 0;
            if (std::fread(&word, sizeof(uint64_t), 1, file_) != 1) {
                return false;
            }
            base_ = words_read_ * 64;
            words_read_++;
            zeros_ = ~word;
            if (zeros_ != 0) {
                return true;
            }
        }
    }

    std::FILE* file_ = nullptr;
    uint64_t region_bits_ = 0;
    uint64_t words_read_ = 0;
    uint64_t base_ = 0;
    uint64_t zeros_ = 0;  // the unset bits of the current word, consumed LSB up
};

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
        } else if (opt == "--bitmap") {
            args.bitmap_path = need_value("--bitmap");
        } else if (opt == "--n") {
            uint64_t value = 0;
            if (!ParseUint64(need_value("--n"), value) || int64_t(value) < -1) {
                std::fprintf(stderr, "bad --n\n");
                return 1;
            }
            args.n = value == 0xFFFF'FFFF'FFFF'FFFFULL ? -1 : int64_t(value);
        } else if (opt == "--skip") {
            if (!ParseUint64(need_value("--skip"), args.skip)) {
                std::fprintf(stderr, "bad --skip\n");
                return 1;
            }
        } else if (opt == "--random") {
            if (!ParseUint64(need_value("--random"), args.random_count) ||
                args.random_count < 1) {
                std::fprintf(stderr, "bad --random\n");
                return 1;
            }
        } else if (opt == "--x_slot") {
            uint64_t value = 0;
            if (!ParseUint64(need_value("--x_slot"), value) ||
                value >= corner::kNumSlots) {
                std::fprintf(stderr, "bad --x_slot\n");
                return 1;
            }
            args.x_slot = uint32_t(value);
        } else if (opt == "--x_sym") {
            uint64_t value = 0;
            if (!ParseUint64(need_value("--x_sym"), value) || value > 5) {
                std::fprintf(stderr, "bad --x_sym\n");
                return 1;
            }
            args.x_sym = uint8_t(value);
        } else if (opt == "--region_div") {
            uint64_t value = 0;
            if (!ParseUint64(need_value("--region_div"), value) || value < 1 ||
                value > 64 || (value & (value - 1)) != 0) {
                std::fprintf(stderr, "bad --region_div (power of two in 1..64)\n");
                return 1;
            }
            args.region_div = int(value);
        } else if (opt == "--out") {
            args.out_path = need_value("--out");
        } else if (opt == "--count_only") {
            args.count_only = true;
        } else {
            solver_args.push_back(opt);
        }
    }
    if (args.bitmap_path.empty()) {
        PrintHelp();
        return 1;
    }

    // ==================== the bitmap ====================
    // (before the solver init: --count_only answers without loading any
    // tables - the scanner needs only the file and region_bits)
    const uint64_t region_bits = edgecov::kEdgeStates / uint64_t(args.region_div);
    {
        std::error_code ec;
        const uintmax_t size = std::filesystem::file_size(args.bitmap_path, ec);
        if (ec || size != region_bits / 8) {
            LOG_CRITICAL("bitmap size", ec ? 0 : uint64_t(size),
                         "does not match region 1/", args.region_div, "(",
                         region_bits / 8, "bytes expected)");
        }
    }

    if (args.count_only) {
        UnhitScanner scanner(args.bitmap_path, region_bits);
        uint64_t count = 0;
        uint64_t first = 0;
        uint64_t last = 0;
        unsigned long long sum = 0;
        uint64_t idx = 0;
        const double t0 = std::chrono::duration<double>(
                              std::chrono::steady_clock::now().time_since_epoch())
                              .count();
        while (scanner.Next(idx)) {
            if (count == 0) {
                first = idx;
            }
            last = idx;
            sum += idx;
            count++;
        }
        const double t1 = std::chrono::duration<double>(
                              std::chrono::steady_clock::now().time_since_epoch())
                              .count();
        std::cout << "[count_only] " << count << " unhit positions in "
                  << args.bitmap_path << " - first " << first << " - last "
                  << last << " - idx sum " << sum << " (" << t1 - t0
                  << " s scan)" << std::endl;
        return 0;
    }

    // ==================== the solver init (main.cpp's sequence) ====================
    // deep candidate solves want a big tt (the 64 MB default can evict the
    // solution path and make the reconstruction OOM) - default to 2000 MB
    {
        bool has_tt_size = false;
        for (const std::string& a : solver_args) {
            has_tt_size |= a == "--tt_size";
        }
        if (!has_tt_size) {
            solver_args.push_back("--tt_size");
            solver_args.push_back("2000");
        }
    }
    {
        std::vector<char*> solver_argv;
        solver_argv.push_back(argv[0]);
        for (std::string& a : solver_args) {
            solver_argv.push_back(a.data());
        }
        Settings(int(solver_argv.size()), solver_argv.data());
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
    LOG_INFO("solver initialized");

    // ==================== the prep + solve setup ====================
    // parity_x (and a solved -> X descent as a by-product) from the corner
    // module; s_max 0 keeps this to the bfs + one dp pass (~1.5 s)
    edgecov::PrepConfig prep_config;
    prep_config.x_slot = args.x_slot;
    prep_config.x_sym = args.x_sym;
    prep_config.s_max = 0;
    prep_config.keep_double_c = true;
    edgecov::Prep prep;
    edgecov::BuildPrep(prep, prep_config, /*require_paths=*/false);
    DecodeSelfTest(prep.parity_x);

    std::FILE* out_file = nullptr;
    if (!args.out_path.empty()) {
        out_file = std::fopen(args.out_path.c_str(), "a");
        if (!out_file) {
            LOG_CRITICAL("cannot open --out", args.out_path);
        }
    }

    LOG_INFO("searching the first", args.n < 0 ? std::string("ALL") : std::to_string(args.n),
             "unhit positions of", args.bitmap_path, "- skipping the first",
             args.skip);

    // ==================== the solve loop ====================
    UnhitScanner scanner(args.bitmap_path, region_bits);
    uint64_t solved_count = 0;
    uint64_t skipped = 0;
    uint64_t seen_unhit = 0;
    std::vector<uint64_t> reservoir;
    uint64_t histogram[64] = {};
    const double t_start = [] {
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }();

    // the per-position solve + report (shared by the lowest-first scan and
    // the random reservoir)
    const auto SolveIdx = [&](uint64_t idx) {
        const State state = StateOfIdx(idx, args.x_slot, args.x_sym, prep.parity_x);
        SearchEvent solution;
        solution.depth = 255;
        SearchManagerCustom(state, [&](const SearchEvent& event) {
            if (event.kind == SearchEventKind::kSolution) {
                solution = event;
            }
        });
        if (solution.depth == 255) {
            LOG_CRITICAL("no solution event for idx", idx,
                         "- the state is not solvable (a decode bug)");
        }

        histogram[solution.depth < 64 ? solution.depth : 63]++;
        solved_count++;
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
        const char* flag = solution.depth >= 32 ? "  *** NEW DEPTH RECORD ***" : "";
        const std::string line = "idx " + std::to_string(idx) + " depth " +
                                  std::to_string(solution.depth) + " state " +
                                  state_str + " moves " + moves + flag;
        std::cout << line << std::endl;
        if (out_file) {
            std::fprintf(out_file, "%s\n", line.c_str());
            std::fflush(out_file);
        }
        if (solved_count % 100 == 0) {
            const double elapsed = std::chrono::duration<double>(
                                       std::chrono::steady_clock::now()
                                           .time_since_epoch())
                                       .count() - t_start;
            std::cout << "[progress] " << solved_count << " solved, "
                      << solved_count / std::max(elapsed, 1e-9)
                      << " positions/s, last idx " << idx << std::endl;
        }
    };

    uint64_t idx = 0;
    if (args.random_count > 0) {
        // pass 1: collect a uniform random sample of the unhit indices
        // (reservoir sampling, deterministic via a fixed seed)
        while (scanner.Next(idx)) {
            seen_unhit++;
            if (reservoir.size() < args.random_count) {
                reservoir.push_back(idx);
            } else {
                const uint64_t j = Mix64(seen_unhit + 0x9E3779B97F4A7C15ULL) %
                                   seen_unhit;
                if (j < args.random_count) {
                    reservoir[size_t(j)] = idx;
                }
            }
        }
        std::cout << "[random] " << seen_unhit << " unhit positions, solving a "
                  << reservoir.size() << "-position uniform sample" << std::endl;
        std::sort(reservoir.begin(), reservoir.end());
        for (uint64_t pick : reservoir) {
            SolveIdx(pick);
        }
    } else {
        while (scanner.Next(idx)) {
            if (skipped < args.skip) {
                skipped++;
                continue;
            }
            if (args.n >= 0 && solved_count >= uint64_t(args.n)) {
                break;
            }
            SolveIdx(idx);
        }
    }

    // ==================== the summary ====================
    const double elapsed = std::chrono::duration<double>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count() - t_start;
    std::cout << "[summary] " << solved_count << " unhit positions solved in "
              << elapsed << " s (" << solved_count / std::max(elapsed, 1e-9)
              << " positions/s)" << std::endl;
    for (int d = 0; d < 64; d++) {
        if (histogram[d] != 0) {
            std::cout << "[summary] depth " << d << ": " << histogram[d] << std::endl;
        }
    }
    if (out_file) {
        std::fclose(out_file);
    }
    return 0;
}
