#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

#include "logger.hpp"
#include "prep.hpp"
#include "self_test.hpp"
#include "settings.hpp"
#include "solve_tail.hpp"
#include "utils.hpp"
#include "walk.hpp"

namespace {

struct Args {
    // the sampling run
    uint64_t k = 1000000000ULL;
    uint64_t seed = 0;
    uint32_t x_slot = edgecov::kDefaultXSlot;
    uint8_t x_sym = edgecov::kDefaultXSym;
    int walk_len = 31;
    int s_max = -1;  // default: walk_len - 27 (validated against dist[solved])
    int region_div = 8;
    int sampling = 3;  // 0 = rows, 1 = naive, 2 = fused, 3 = alias (default)
    int row_bits = 16;
    int interleave = 4;
    bool early_marks = true;
    bool permute_index = false;
    bool filter_dup = false;  // the duplicate-rotation filtered measure

    uint64_t checkpoint_base = 1000000ULL;
    int num_devices = 0;  // 0 = all gpus
    std::string dump_walks_path;
    uint64_t dump_walks_count = 0;
    std::string dump_bitmap_path;
    std::string dump_descent_path;
    std::string prep_cache;  // "" disables; default <root>/edge_coverage/cache/...
    bool check_x = false;
    bool self_test = false;
    double sync_period = 300.0;  // the sync/merge cadence in seconds
    uint64_t solve_tail = 0;     // stop + solve exactly when unhit <= this
    bool solve_tail_self = false;  // solve the unhit at X itself (hub runs)
    std::string out_path;        // the tail results file ("" = stdout only)
    std::string solve_bitmap;    // offline mode: solve a bitmap file's unhit
    int64_t n = -1;              // offline mode: solve at most the first n
    uint64_t skip = 0;           // offline mode: skip the first s unhit
};


void PrintHelp() {
    std::cout <<
        "edge_cov: edge state distribution of 31-move walks to a fixed corner state\n"
        "\n"
        "  --k <n>                walks to sample (default 1e9)\n"
        "  --seed <n>             random seed (default 0)\n"
        "  --x_slot <n>           corner slot of X (default 1922819, the smallest of the\n"
        "                         3x slots among the 33 origin depth-31 positions)\n"
        "  --x_sym <n>            corner sym of X (default 0)\n"
        "  --walk_len <n>         moves per walk (default 31)\n"
        "  --s_max <n>            slack range of the C table (default walk_len-27)\n"
        "  --region_div <n>       stored region = 1/n of the index range (default 8)\n"
        "  --sampling <mode>      alias | fused | rows | naive (default alias:\n"
        "                         Walker alias sampling - one 4-byte entry per\n"
        "                         rotation, NO scan, ~9.5e8 walks/s on a 4070\n"
        "                         (6.4x the original), distribution-exact to\n"
        "                         ~1e-5 but not walk-identical to the old\n"
        "                         runs. 'fused' = the bit-identical fast mode;\n"
        "                         'rows' = the leaner-tables fallback for\n"
        "                         small vram)\n"
        "  --row_bits <n>         row quantization, 16 | 32 (default 16)\n"
        "  --interleave <n>       walks per thread, 1 | 2 | 4 | 8 (default 4;\n"
        "                         8 only with --sampling alias)\n"
        "  --no_early_marks       disable marking states when a walk passes X\n"
        "                         before the final move (default: on - each such\n"
        "                         visit is a free <=walk_len witness)\n"
        "  --filter_dup           sample uniformly from the paths with NO adjacent\n"
        "                         DuplicateRotations pair (the 'clean' measure):\n"
        "                         the shallow/free end states lose most of their\n"
        "                         reordering multiplicity (measured: 95.4% of\n"
        "                         unfiltered walks contain a dup pair), the deep\n"
        "                         tail gains (d30 mass x1.9 measured) - flatter\n"
        "                         coverage per walk. ALIAS MODE ONLY; the alias\n"
        "                         rows grow 19x (last-move tracked, ~900 MB on\n"
        "                         device) and drop out of L2 - expect ~2-3x\n"
        "                         slower walks and a proportionally higher\n"
        "                         distinct-per-walk on the tail\n"
        "  --permute_index <b>    idx' = idx * 15485863 % N for the region test (default 0)\n"
        "  --checkpoint_base <n>  first checkpoint walk count, then doubling (default 1e6)\n"
        "  --devices <n>          number of gpus (0 = all, default 0)\n"
        "  --dump_walks <n> <f>   dump the first n walks (moves, edges, idx) for validation\n"
        "  --dump_bitmap <f>      write the raw bitmap after the run\n"
        "  --dump_descent <f>     write the solved -> X descent move list\n"
        "  --prep_cache <f>       prep cache file ('' = the default location, 'none' disables)\n"
        "  --sync_period <s>      the sync/merge cadence in seconds (default\n"
        "                         300; the multi-gpu bitmaps merge and the\n"
        "                         unhit count is checked each segment; 0 =\n"
        "                         only the geometric checkpoints)\n"
        "  --solve_tail <n>       stop the walk at the first sync where the\n"
        "                         unhit count is <= n and solve the remaining\n"
        "                         positions EXACTLY, in-process (the single\n"
        "                         executable end-to-end: no bitmap file, no\n"
        "                         separate edge_search run). Direct runs solve\n"
        "                         the unhit states of X's slot; hub runs\n"
        "                         (--walk_len < 31, X at corner distance < 27)\n"
        "                         derive them through the corner paths to the\n"
        "                         distance-27 targets and solve the candidates.\n"
        "                         Capped at 1e6\n"
        "  --solve_tail_self      with --solve_tail on a HUB run: solve the\n"
        "                         unhit at X ITSELF (prove X's own corner\n"
        "                         state: witnessed <= walk_len + solved tail)\n"
        "                         instead of deriving to the d27 targets. The\n"
        "                         solved depths close the images at corner\n"
        "                         states within L <= 31 - depth moves of X\n"
        "                         (farther targets keep those images open -\n"
        "                         the default derivation is the complete\n"
        "                         variant for them)\n"
        "  --out <file>           append the tail's solve results to this file\n"
        "  --solve_bitmap <f>     OFFLINE mode: no walking - scan a bitmap\n"
        "                         file's unhit positions and solve them (the\n"
        "                         same tail machinery; --n caps the solves,\n"
        "                         --skip resumes). Needs the X/walk_len that\n"
        "                         produced the bitmap\n"
        "  --n <count>            offline mode: solve at most the first n unhit\n"
        "                         (-1 = all)\n"
        "  --skip <count>         offline mode: skip the first s unhit (resume)\n"
        "  --check_x              per-sym diagnostic for --x_slot, then exit\n"
        "  --self_test            small case validation (X' at dist 3, slack 2)\n"
        "  --root_path <path>     path to the puppet-cube-v2 repo root\n"
        "  -l <level>             log level (critical|error|warning|info|all|extra|memory)\n"
        "  -h                     this help\n";
}


bool ParseUint64(const char* text, uint64_t& out) {
    try {
        out = std::stoull(text);
        return true;
    } catch (...) {
        return false;
    }
}

bool ParseUint32(const char* text, uint32_t& out) {
    uint64_t value = 0;
    if (!ParseUint64(text, value) || value > 0xFFFFFFFFULL) {
        return false;
    }
    out = uint32_t(value);
    return true;
}


void ParseLogLevel(const char* text) {
    const std::string level = text;
    if (level == "critical") {
        Logger::SetLoggerLevel(LoggerLevel::kCriticalError);
    } else if (level == "error") {
        Logger::SetLoggerLevel(LoggerLevel::kError);
    } else if (level == "warning") {
        Logger::SetLoggerLevel(LoggerLevel::kWarning);
    } else if (level == "info") {
        Logger::SetLoggerLevel(LoggerLevel::kInfo);
    } else if (level == "all") {
        Logger::SetLoggerLevel(LoggerLevel::kAll);
    } else if (level == "extra") {
        Logger::SetLoggerLevel(LoggerLevel::kExtra);
    } else if (level == "memory") {
        Logger::SetLoggerLevel(LoggerLevel::kMemory);
    } else {
        LOG_WARNING("not recognized log level:", level);
    }
}


// the default root path: <argv0 dir>/../../ (build_edge/bin/edge_cov ->
// the repo root), the same convention as the main binary
std::string DefaultRootPath(const char* argv0) {
    std::string path = argv0 ? argv0 : "";
    const std::size_t place = path.find_last_of("/\\");
    if (place != std::string::npos) {
        path = path.substr(0, place);
    } else {
        path = ".";
    }
    path.append("/../../");
    return path;
}


// ==================== --check_x ====================
// answers the live combo question before a run: for every sym of the
// requested slot, whether it is a live combo, dist[solved], C[solved][s]
// for all s, and the parity - plus a census of all h=27 slots
void RunCheckX(const Args& args, int s_max) {
    // the census: do all distance-27 slots have all 6 syms live?
    {
        uint32_t h27_slots = 0;
        uint32_t h27_all_live = 0;
        uint32_t h27_live_combos = 0;
        std::vector<uint32_t> missing;
        for (uint32_t slot = 0; slot < corner::kNumSlots; slot++) {
            if ((corner::word[size_t(slot) * corner::kNumSym] & 0xFF) != 27) {
                continue;
            }
            h27_slots++;
            uint32_t live = 0;
            for (int sym = 0; sym < corner::kNumSym; sym++) {
                live += edgecov::IsLiveCombo(slot, uint8_t(sym)) ? 1u : 0u;
            }
            h27_live_combos += live;
            if (live == corner::kNumSym) {
                h27_all_live++;
            } else if (missing.size() < 16) {
                missing.push_back(slot);
            }
        }
        LOG_ALL("[check_x] corner slots at distance 27:", h27_slots,
                "- with all 6 syms live:", h27_all_live,
                "- live combos:", h27_live_combos, "of", h27_slots * 6);
        if (!missing.empty()) {
            LOG_ALL("[check_x] slots with missing syms:", missing);
        }
    }

    for (int sym = 0; sym < corner::kNumSym; sym++) {
        if (!edgecov::IsLiveCombo(args.x_slot, uint8_t(sym))) {
            LOG_ALL("[check_x] slot", args.x_slot, "sym", sym, ": PHANTOM combo");
            continue;
        }
        edgecov::PrepConfig config;
        config.x_slot = args.x_slot;
        config.x_sym = uint8_t(sym);
        config.s_max = s_max;
        config.keep_double_c = true;
        edgecov::Prep prep;
        edgecov::BuildPrep(prep, config, /*require_paths=*/false);
        std::string cs;
        for (int s = 0; s <= s_max; s++) {
            cs += (s ? " " : "") + std::to_string(prep.c_solved[s]);
        }
        const bool usable = prep.dist_solved == 27 &&
                            prep.c_solved[s_max] > 0;
        LOG_ALL("[check_x] slot", args.x_slot, "sym", sym, ":",
                usable ? "USABLE as X" : "NOT usable as X",
                "- dist[solved]:", prep.dist_solved,
                "- C[solved][0..", s_max, "]:", cs,
                "- parity:", int(prep.parity_x),
                "- eccentricity:", prep.max_level,
                "- visited:", prep.visited);
    }
}


// yields the unhit idx values in ascending order from a raw bitmap file
// (the fixed scanner: fully-set words skip in O(1) - the common case on a
// dense bitmap; mirrors search_unhit.cpp)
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
    uint64_t zeros_ = 0;
};


// the OFFLINE tail: no walking - scan a bitmap file's unhit and solve them
// (the same machinery the in-run --solve_tail trigger uses)
int RunOfflineTail(const Args& args,
                   const std::vector<std::string>& solver_args,
                   const char* argv0) {
    const uint64_t region_bits =
        edgecov::kEdgeStates / uint64_t(args.region_div);
    {
        std::error_code ec;
        const uintmax_t size = std::filesystem::file_size(args.solve_bitmap, ec);
        if (ec || size != region_bits / 8) {
            LOG_CRITICAL("bitmap size", ec ? 0 : uint64_t(size),
                         "does not match region 1/", args.region_div, "(",
                         region_bits / 8, "bytes expected)");
        }
    }
    // the minimal prep: parity + distances only (no rows, no C tables)
    edgecov::PrepConfig prep_config;
    prep_config.x_slot = args.x_slot;
    prep_config.x_sym = args.x_sym;
    prep_config.s_max = 0;
    prep_config.build_rows = false;
    prep_config.build_c_float = false;
    edgecov::Prep prep;
    edgecov::BuildPrep(prep, prep_config, /*require_paths=*/false);

    std::vector<uint64_t> unhit;
    {
        UnhitScanner scanner(args.solve_bitmap, region_bits);
        uint64_t idx = 0;
        uint64_t skipped = 0;
        while (scanner.Next(idx)) {
            if (skipped < args.skip) {
                skipped++;
                continue;
            }
            if (args.n >= 0 && int64_t(unhit.size()) >= args.n) {
                break;
            }
            unhit.push_back(idx);
        }
        LOG_ALL("offline tail:", unhit.size(), "unhit positions selected",
                "of the remaining (skipped", skipped, ")");
    }
    edgecov::RunSolveTail(prep, args.walk_len, args.region_div, unhit,
                          solver_args, argv0, args.out_path,
                          args.solve_tail_self, args.n < 0);
    return 0;
}

}  // namespace


int main(int argc, char* argv[]) {
    FixAllocatorThreshold();
    Args args;
    std::string root_path_override;
    std::vector<std::string> solver_args;  // the passthrough (the tail)

    for (int i = 1; i < argc; i++) {
        const std::string opt = argv[i];
        auto need_value = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                LOG_CRITICAL("missing argument for", name);
            }
            return argv[++i];
        };
        if (opt == "-h" || opt == "--help") {
            PrintHelp();
            return 0;
        } else if (opt == "-l") {
            ParseLogLevel(need_value("-l"));
        } else if (opt == "--k") {
            if (!ParseUint64(need_value("--k"), args.k)) {
                LOG_CRITICAL("bad --k");
            }
        } else if (opt == "--seed") {
            if (!ParseUint64(need_value("--seed"), args.seed)) {
                LOG_CRITICAL("bad --seed");
            }
        } else if (opt == "--x_slot") {
            if (!ParseUint32(need_value("--x_slot"), args.x_slot)) {
                LOG_CRITICAL("bad --x_slot");
            }
        } else if (opt == "--x_sym") {
            uint32_t value = 0;
            if (!ParseUint32(need_value("--x_sym"), value) || value > 5) {
                LOG_CRITICAL("bad --x_sym");
            }
            args.x_sym = uint8_t(value);
        } else if (opt == "--walk_len") {
            uint32_t value = 0;
            if (!ParseUint32(need_value("--walk_len"), value) || value < 1 || value > 34) {
                LOG_CRITICAL("bad --walk_len (1..34)");
            }
            args.walk_len = int(value);
        } else if (opt == "--s_max") {
            uint32_t value = 0;
            if (!ParseUint32(need_value("--s_max"), value) || value > 7) {
                LOG_CRITICAL("bad --s_max (0..7)");
            }
            args.s_max = int(value);
        } else if (opt == "--region_div") {
            uint32_t value = 0;
            if (!ParseUint32(need_value("--region_div"), value) || value < 1 || value > 64) {
                LOG_CRITICAL("bad --region_div");
            }
            args.region_div = int(value);
        } else if (opt == "--sampling") {
            const std::string mode = need_value("--sampling");
            if (mode == "rows") {
                args.sampling = 0;
            } else if (mode == "naive") {
                args.sampling = 1;
            } else if (mode == "fused") {
                args.sampling = 2;
            } else if (mode == "alias") {
                args.sampling = 3;
            } else {
                LOG_CRITICAL("--sampling must be rows, naive, fused or alias");
            }
        } else if (opt == "--row_bits") {
            uint32_t value = 0;
            if (!ParseUint32(need_value("--row_bits"), value) ||
                (value != 16 && value != 32)) {
                LOG_CRITICAL("bad --row_bits (16 | 32)");
            }
            args.row_bits = int(value);
        } else if (opt == "--interleave") {
            uint32_t value = 0;
            if (!ParseUint32(need_value("--interleave"), value) ||
                (value != 1 && value != 2 && value != 4 && value != 8)) {
                LOG_CRITICAL("bad --interleave (1 | 2 | 4 | 8)");
            }
            args.interleave = int(value);
        } else if (opt == "--no_early_marks") {
            args.early_marks = false;
        } else if (opt == "--filter_dup") {
            args.filter_dup = true;
        } else if (opt == "--permute_index") {
            uint64_t value = 0;
            if (!ParseUint64(need_value("--permute_index"), value)) {
                LOG_CRITICAL("bad --permute_index");
            }
            args.permute_index = value != 0;
        } else if (opt == "--checkpoint_base") {
            if (!ParseUint64(need_value("--checkpoint_base"), args.checkpoint_base) ||
                args.checkpoint_base < 1) {
                LOG_CRITICAL("bad --checkpoint_base");
            }
        } else if (opt == "--devices") {
            uint32_t value = 0;
            if (!ParseUint32(need_value("--devices"), value) || value > 64) {
                LOG_CRITICAL("bad --devices (0..64, 0 = all)");
            }
            args.num_devices = int(value);
        } else if (opt == "--dump_walks") {
            if (!ParseUint64(need_value("--dump_walks"), args.dump_walks_count) ||
                args.dump_walks_count < 1) {
                LOG_CRITICAL("bad --dump_walks");
            }
            args.dump_walks_path = need_value("--dump_walks <count> <file>");
        } else if (opt == "--dump_bitmap") {
            args.dump_bitmap_path = need_value("--dump_bitmap");
        } else if (opt == "--dump_descent") {
            args.dump_descent_path = need_value("--dump_descent");
        } else if (opt == "--prep_cache") {
            args.prep_cache = need_value("--prep_cache");
        } else if (opt == "--check_x") {
            args.check_x = true;
        } else if (opt == "--self_test") {
            args.self_test = true;
        } else if (opt == "--sync_period") {
            char* end = nullptr;
            const double value = std::strtod(need_value("--sync_period"), &end);
            if (end == nullptr || *end != '\0' || value < 0) {
                LOG_CRITICAL("bad --sync_period");
            }
            args.sync_period = value;
        } else if (opt == "--solve_tail") {
            if (!ParseUint64(need_value("--solve_tail"), args.solve_tail)) {
                LOG_CRITICAL("bad --solve_tail");
            }
            if (args.solve_tail > 1000000ULL) {
                LOG_CRITICAL("--solve_tail is capped at 1e6 (got",
                             args.solve_tail, ") - raise --k instead");
            }
        } else if (opt == "--solve_tail_self") {
            args.solve_tail_self = true;
        } else if (opt == "--out") {
            args.out_path = need_value("--out");
        } else if (opt == "--solve_bitmap") {
            args.solve_bitmap = need_value("--solve_bitmap");
        } else if (opt == "--n") {
            uint64_t value = 0;
            if (!ParseUint64(need_value("--n"), value)) {
                LOG_CRITICAL("bad --n");
            }
            args.n = int64_t(value);
        } else if (opt == "--skip") {
            if (!ParseUint64(need_value("--skip"), args.skip)) {
                LOG_CRITICAL("bad --skip");
            }
        } else if (opt == "--root_path") {
            root_path_override = need_value("--root_path");
        } else {
            // unknown tokens pass through to the solver's Settings (in
            // order - option and value alike; the tail is the only consumer)
            solver_args.push_back(opt);
        }
    }

    Settings::SetRootPath(!root_path_override.empty() ? root_path_override
                                                      : DefaultRootPath(argv[0]));
    if (args.s_max < 0) {
        args.s_max = args.walk_len - 27;  // the default X sits at corner distance 27
    }
    if (args.s_max < 0) {
        LOG_CRITICAL("walk_len", args.walk_len,
                     "is shorter than the corner distance 27 - no walk to X exists");
    }

    RotationInit();
    corner::Init();
    edgecov::BuildEm();

    if (args.check_x) {
        RunCheckX(args, args.s_max);
        return 0;
    }

    if (args.self_test) {
        const int mode = args.filter_dup ? edgecov::kModeAlias
                        : args.sampling == 1    ? edgecov::kModeNaive
                        : args.sampling == 2    ? edgecov::kModeFused
                        : args.sampling == 3    ? edgecov::kModeAlias
                        : args.row_bits == 16   ? edgecov::kModeRows16
                                                : edgecov::kModeRows32;
        const uint64_t samples =
            std::clamp<uint64_t>(args.k, 100000ULL, 2000000ULL);
        if (samples != args.k) {
            LOG_WARNING("--self_test clamps the sample count to [1e5, 2e6]:",
                        samples);
        }
        return edgecov::RunSelfTest(mode, samples, args.filter_dup);
    }

    if (!args.solve_bitmap.empty()) {
        if (args.n == 0) {
            LOG_CRITICAL("--n 0 solves nothing");
        }
        return RunOfflineTail(args, solver_args, argv[0]);
    }

    // ==================== the prep (build or cache) ====================
    if (args.region_div < 1 || args.region_div > 64 ||
        (args.region_div & (args.region_div - 1)) != 0) {
        LOG_CRITICAL("--region_div must be a power of two in 1..64");
    }
    if (args.sampling == 0 && args.row_bits != 16 && args.row_bits != 32) {
        LOG_CRITICAL("--row_bits must be 16 or 32");
    }

    edgecov::PrepConfig prep_config;
    prep_config.x_slot = args.x_slot;
    prep_config.x_sym = args.x_sym;
    prep_config.s_max = args.s_max;
    prep_config.build_rows = args.sampling != 1 && !args.filter_dup;
    prep_config.build_c_float = args.sampling == 1;
    prep_config.row_bits = args.row_bits;
    prep_config.filter_dup = args.filter_dup;
    if (args.filter_dup && args.sampling != 3) {
        LOG_CRITICAL("--filter_dup supports --sampling alias only");
    }

    std::string cache_path = args.prep_cache;  // "" = default location, "none" = off
    if (cache_path.empty()) {
        // the default cache location: <root>/edge_coverage/cache/
        cache_path = Settings::GetRootPath() + "edge_coverage/cache/prep_" +
                     std::to_string(args.x_slot) + "_" + std::to_string(int(args.x_sym)) +
                     "_s" + std::to_string(args.s_max) + "_" +
                     (args.filter_dup
                          ? "frows16"
                          : (args.sampling == 1
                                 ? "cfloat"
                                 : (args.row_bits == 16 ? "rows16" : "rows32"))) +
                     ".bin";
    } else if (cache_path == "none") {
        cache_path = "";
    }

    edgecov::Prep prep;
    if (!cache_path.empty() && edgecov::LoadPrepCache(prep, prep_config, cache_path)) {
        LOG_ALL("prep: loaded from cache", cache_path);
    } else {
        edgecov::BuildPrep(prep, prep_config);
        if (!cache_path.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(
                std::filesystem::path(cache_path).parent_path(), ec);
            edgecov::SavePrepCache(prep, cache_path);
            LOG_ALL("prep: cache written to", cache_path);
        }
    }

    if (prep.dist_solved + args.s_max != args.walk_len) {
        LOG_CRITICAL("walk_len", args.walk_len, "!= dist[solved] + s_max (",
                     prep.dist_solved, "+", args.s_max,
                     ") - the C table only covers that walk length");
    }
    LOG_ALL("run: X = (", args.x_slot, ",", int(args.x_sym), ") - parity",
            int(prep.parity_x), "- C[solved][s_max]", prep.c_solved[args.s_max]);
    if (prep.filter_dup) {
        LOG_ALL("run: clean measure - F[solved][s_max]",
                prep.f_solved[args.s_max], "(",
                100.0 * prep.f_solved[args.s_max] /
                    std::max(prep.c_solved[args.s_max], 1e-300),
                "% of the paths)");
    }

    if (!args.dump_descent_path.empty()) {
        SaveFileAtomic("descent dump", args.dump_descent_path,
                       [&](std::FILE* file) {
                           for (uint8_t rot : prep.descent) {
                               if (std::fprintf(file, "%s\n",
                                                idx_to_rot_rep[rot].name.c_str()) < 0) {
                                   return false;
                               }
                           }
                           return true;
                       });
    }

    edgecov::RunConfig run_config;
    run_config.k = args.k;
    run_config.seed = args.seed;
    run_config.s_max = args.s_max;
    run_config.walk_len = args.walk_len;
    run_config.region_div = args.region_div;
    run_config.mode = args.sampling == 1     ? edgecov::kModeNaive
                      : args.sampling == 2   ? edgecov::kModeFused
                      : args.sampling == 3   ? edgecov::kModeAlias
                      : args.row_bits == 16  ? edgecov::kModeRows16
                                             : edgecov::kModeRows32;
    run_config.interleave = args.interleave;
    run_config.early_marks = args.early_marks;
    run_config.permute_index = args.permute_index;
    run_config.checkpoint_base = args.checkpoint_base;
    run_config.num_devices = args.num_devices;
    run_config.dump_walks_path = args.dump_walks_path;
    run_config.dump_walks_count = args.dump_walks_count;
    run_config.dump_bitmap_path = args.dump_bitmap_path;
    run_config.sync_period_s = args.sync_period;
    run_config.solve_tail = args.solve_tail;
    std::vector<uint64_t> tail = edgecov::RunSampling(prep, run_config);
    if (!tail.empty()) {
        edgecov::RunSolveTail(prep, args.walk_len, args.region_div, tail,
                              solver_args, argv[0], args.out_path,
                              args.solve_tail_self, /*tail_complete=*/true);
    } else if (args.solve_tail > 0) {
        LOG_WARNING("no tail triggered - either full coverage (see the",
                    "run log) or k was reached with the unhit count still",
                    "above --solve_tail");
    }
    return 0;
}
