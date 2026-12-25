#include "prep.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

#include "logger.hpp"
#include "piece_geometry.hpp"
#include "utils.hpp"

namespace edgecov {

uint8_t em[kNumRot][24];

namespace {

double NowSec() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

uint32_t ComboIndex(uint32_t slot, uint8_t sym) {
    return slot * corner::kNumSym + sym;
}

// ==================== the BFS distance to X ====================
// The corner move graph is undirected, so a forward BFS from X gives
// dist[v] = distance(v, X) over the live combos. Slot ids were assigned
// in BFS discovery order from solved; successors of live combos are live,
// so the BFS never leaves the live set.
struct BfsResult {
    std::vector<uint8_t> dist;
    uint64_t visited = 0;
    int max_level = -1;
};

void BfsDist(BfsResult& result, uint32_t x_slot, uint8_t x_sym) {
    const uint32_t n = corner::kNumSlots * corner::kNumSym;
    std::vector<std::atomic<uint8_t>> atomic_dist(n);
    const uint32_t x = ComboIndex(x_slot, x_sym);
    for (auto& d : atomic_dist) {
        d.store(0xFF, std::memory_order_relaxed);
    }
    atomic_dist[x].store(0, std::memory_order_relaxed);

    std::vector<uint32_t> frontier{x};
    uint64_t visited = 1;
    int level = 0;
    for (; !frontier.empty(); level++) {
        if (level > 60) {
            LOG_CRITICAL("BFS runaway (level >", level, ")");
        }
        const uint64_t chunk = 8192;
        const uint64_t num_chunks = (frontier.size() + chunk - 1) / chunk;
        std::vector<std::vector<uint32_t>> buffers(num_chunks);
        ParallelFor(frontier.size(), chunk, [&](uint64_t lo, uint64_t hi) {
            auto& out = buffers[lo / chunk];
            for (uint64_t i = lo; i < hi; i++) {
                const uint32_t v = frontier[i];
                uint32_t slot = v / corner::kNumSym;
                uint8_t sym = uint8_t(v % corner::kNumSym);
                for (int rot = 0; rot < kNumRot; rot++) {
                    uint32_t nslot = slot;
                    uint8_t nsym = sym;
                    if (!corner::Rotate(nslot, nsym, uint8_t(rot))) {
                        continue;
                    }
                    const uint32_t u = ComboIndex(nslot, nsym);
                    uint8_t expect = 0xFF;
                    if (atomic_dist[u].compare_exchange_strong(
                            expect, uint8_t(level + 1), std::memory_order_relaxed)) {
                        out.push_back(u);
                    }
                }
            }
        });
        size_t total = 0;
        for (const auto& b : buffers) {
            total += b.size();
        }
        std::vector<uint32_t> next;
        next.reserve(total);
        for (auto& b : buffers) {
            next.insert(next.end(), b.begin(), b.end());
        }
        visited += next.size();
        frontier = std::move(next);
    }

    result.dist.resize(n);
    for (uint32_t i = 0; i < n; i++) {
        result.dist[i] = atomic_dist[i].load(std::memory_order_relaxed);
    }
    result.visited = visited;
    result.max_level = level - 1;
}


// the live states bucketed by their distance to X (the DP iteration order)
void BuildLevels(const std::vector<uint8_t>& dist,
                 std::vector<std::vector<uint32_t>>& levels, int max_level) {
    levels.assign(size_t(max_level) + 1, {});
    std::vector<size_t> count(size_t(max_level) + 1, 0);
    for (uint8_t d : dist) {
        if (d != 0xFF) {
            count[d]++;
        }
    }
    for (size_t d = 0; d < levels.size(); d++) {
        levels[d].reserve(count[d]);
    }
    for (uint32_t v = 0; v < dist.size(); v++) {
        if (dist[v] != 0xFF) {
            levels[dist[v]].push_back(v);
        }
    }
}

}  // namespace


void BuildRenumbering(Prep& prep) {
    const double t0 = NowSec();
    const uint32_t n = corner::kNumSlots * corner::kNumSym;
    const int walk_len = prep.dist_solved + prep.s_max;

    // dist0[v] = distance(solved, v): a BFS from the solved combo (slot 0,
    // sym 0). Reuses the X-BFS shape; the graph is undirected.
    BfsResult bfs0;
    BfsDist(bfs0, 0, 0);
    if (bfs0.visited != corner::kExpectedReachable) {
        LOG_CRITICAL("BFS from solved visited", bfs0.visited, "states, expected",
                     uint64_t(corner::kExpectedReachable));
    }

    // usable: dist(solved,v) + dist(v,X) + s <= walk_len for some s in
    // [0, s_max] - s = 0 is the loosest, so the combo filter is
    // dist(solved,v) + dist(v,X) <= walk_len. A walk at (v, s) has made
    // walk_len - dist[v] - s moves, which must be >= dist(solved, v) -
    // and the successor argument (one move changes dist(solved,.) by at
    // most 1) keeps every reachable successor inside the set, so the
    // walk can never leave it.
    prep.new_of_old.assign(n, kNotUsable);
    prep.old_of_new.clear();
    prep.old_of_new.reserve(n / 64);
    for (uint32_t v = 0; v < n; v++) {
        const uint8_t d0 = bfs0.dist[v];
        const uint8_t dx = prep.dist[v];
        if (d0 == 0xFF || dx == 0xFF ||
            int(d0) + int(dx) > walk_len) {
            continue;  // not usable at any slack
        }
        prep.new_of_old[v] = uint32_t(prep.old_of_new.size());
        prep.old_of_new.push_back(v);
    }
    prep.num_usable = uint32_t(prep.old_of_new.size());
    LOG_ALL("prep: renumbering built in", NowSec() - t0, "s -",
            prep.num_usable, "usable combos of", n, "-",
            uint64_t(prep.num_usable) * (prep.s_max + 1) * 72 / (1024 * 1024),
            "MiB alias rows (was",
            uint64_t(n) * (prep.s_max + 1) * 72 / (1024 * 1024), "MiB)");
}


void BuildEm() {
    const piece_geometry::EdgeSymmetryData ed = piece_geometry::BuildEdgeSymmetryData();
    for (int rot = 0; rot < kNumRot; rot++) {
        for (int pos = 0; pos < kNumEdges; pos++) {
            const uint8_t np = ed.idx_piece_rot[rot][pos];
            for (int mk = 0; mk < 2; mk++) {
                if (np == pos) {
                    em[rot][pos * 2 + mk] = uint8_t(pos * 2 + mk);
                    continue;
                }
                const Vec3i d = ed.idx_to_xyz_orient[pos][mk];
                const Vec3i nd = MatVecMul(idx_to_rot_rep[rot].matrix, d);
                em[rot][pos * 2 + mk] =
                    uint8_t(np * 2 + ed.xyz_to_idx_orient[np].at(nd));
            }
        }
    }
    for (int rot = 0; rot < kNumRot; rot++) {
        // bijectivity of em[rot] over the 24 (slot, marker) cells
        uint32_t seen = 0;
        for (int cell = 0; cell < 24; cell++) {
            const uint32_t t = em[rot][cell];
            if (seen & (1u << t)) {
                LOG_CRITICAL("em[", rot, "] is not a bijection");
            }
            seen |= 1u << t;
        }
        // the marker parity invariant: every rotation flips the markers of
        // an even number of edges (the edge orientation parity the encode
        // drops) - the same check as joint.cpp's pair model build
        uint16_t flipped = 0;
        for (int t = 0; t < kNumEdges; t++) {
            const uint16_t e2 = em[rot][t * 2];
            flipped |= uint16_t(e2 & 1) << (e2 >> 1);
        }
        if (std::popcount(flipped) % 2 != 0) {
            LOG_CRITICAL("em[", rot, "] flips an odd number of markers");
        }
    }
}


bool IsLiveCombo(uint32_t slot, uint8_t sym) {
    corner::EnsureConjState();
    // the identity on live combos, the reachable escape on phantoms
    return corner::conj_state[ComboIndex(slot, sym)] == ((slot << 3) | sym);
}


void BuildPrep(Prep& prep, const PrepConfig& config, bool require_paths) {
    const double t0 = NowSec();
    prep = Prep{};
    prep.x_slot = config.x_slot;
    prep.x_sym = config.x_sym;
    prep.s_max = config.s_max;

    if (config.s_max < 0 || config.s_max > 7) {
        LOG_CRITICAL("s_max must be 0..7, got", config.s_max);
    }
    if (config.x_slot >= corner::kNumSlots || config.x_sym >= corner::kNumSym) {
        LOG_CRITICAL("X out of range:", config.x_slot, config.x_sym);
    }
    if (!IsLiveCombo(config.x_slot, config.x_sym)) {
        LOG_CRITICAL("X = (", config.x_slot, ",", int(config.x_sym),
                     ") is a phantom (slot, sym) combo - no walk can end there;"
                     " pick a live combo (--check_x lists them)");
    }

    BfsResult bfs;
    BfsDist(bfs, config.x_slot, config.x_sym);
    prep.dist = std::move(bfs.dist);
    prep.visited = bfs.visited;
    prep.max_level = bfs.max_level;
    if (prep.visited != corner::kExpectedReachable) {
        LOG_CRITICAL("BFS from X visited", prep.visited, "states, expected",
                     uint64_t(corner::kExpectedReachable),
                     "- X is not on the live component");
    }
    prep.dist_solved = prep.dist[ComboIndex(0, 0)];
    LOG_ALL("prep: bfs done in", NowSec() - t0, "s - visited", prep.visited,
            "- eccentricity of X:", prep.max_level,
            "- dist[solved]:", prep.dist_solved);
    if (prep.dist_solved < 0) {
        LOG_CRITICAL("solved is not reachable from X");
    }

    // ==================== the C DP ====================
    // C[v][s] = # paths of length dist[v] + s from v to X:
    //   C[X][0] = 1 (the empty path; the recurrence at (X, 0) gives 0)
    //   C[v][s] = sum over legal moves of C[u][s - (1 + dist[u] - dist[v])]
    // A move changes dist by at most 1, so the cost is 0..2; cost-0 moves
    // read C[u][s] with dist[u] = dist[v]-1 (processed earlier in the same
    // s pass - the levels run ascending), cost-1/2 read earlier s passes.
    const uint32_t n = corner::kNumSlots * corner::kNumSym;
    const size_t stride = size_t(config.s_max + 1) * n;
    prep.c.assign(stride, 0.0);
    const uint32_t x = ComboIndex(config.x_slot, config.x_sym);

    std::vector<std::vector<uint32_t>> levels;
    BuildLevels(prep.dist, levels, prep.max_level);

    if (config.build_rows) {
        if (config.row_bits == 16) {
            prep.rows16.assign(size_t(config.s_max + 1) * n * 18, 0);
        } else if (config.row_bits == 32) {
            prep.rows32.assign(size_t(config.s_max + 1) * n * 18, 0.0f);
        } else {
            LOG_CRITICAL("row_bits must be 16 or 32, got", config.row_bits);
        }
    }

    const double t_dp = NowSec();
    double c_max = 0;
    std::atomic<uint64_t> zr_moves{0};
    std::atomic<uint64_t> zr_max_frac{0};
    for (int s = 0; s <= config.s_max; s++) {
        double* cs = prep.c.data() + size_t(s) * n;
        for (int d = 0; d <= prep.max_level; d++) {
            const auto& lvl = levels[size_t(d)];
            ParallelFor(lvl.size(), 4096, [&](uint64_t lo, uint64_t hi) {
                for (uint64_t i = lo; i < hi; i++) {
                    const uint32_t v = lvl[i];
                    if (s == 0 && v == x) {
                        cs[x] = 1.0;  // the empty path base
                        continue;
                    }
                    const uint32_t slot = v / corner::kNumSym;
                    const uint8_t sym = uint8_t(v % corner::kNumSym);
                    double w[18];
                    double total = 0;
                    for (int rot = 0; rot < kNumRot; rot++) {
                        w[rot] = 0;
                        uint32_t nslot = slot;
                        uint8_t nsym = sym;
                        if (!corner::Rotate(nslot, nsym, uint8_t(rot))) {
                            continue;
                        }
                        const uint32_t u = ComboIndex(nslot, nsym);
                        const int du = prep.dist[u];
                        if (du == 0xFF || du - d < -1 || du - d > 1) {
                            LOG_CRITICAL("BFS table inconsistent at", u);
                        }
                        const int t = s - (1 + du - d);
                        if (t < 0) {
                            continue;
                        }
                        w[rot] = prep.c[size_t(t) * n + u];
                        total += w[rot];
                    }
                    cs[v] = total;
                    if (config.build_rows && total > 0) {
                        // the cumulative weights of the 18 rotations
                        // (standard order, the entry index IS the rotation),
                        // quantized to the row total; rows with total 0
                        // stay all zero (such states are never visited)
                        const size_t base =
                            (size_t(v) * size_t(config.s_max + 1) + size_t(s)) * 18;
                        double acc = 0;
                        if (config.row_bits == 16) {
                            uint32_t q_prev = 0;
                            for (int m = 0; m < 18; m++) {
                                acc += w[m];
                                const uint32_t q = uint32_t(
                                    std::lround(acc * 65535.0 / total));
                                prep.rows16[base + m] =
                                    uint16_t(std::min(q, 65535u));
                                // moves whose true weight is positive but
                                // rounds to a zero u16 step are never
                                // sampled: count them (atomically - this
                                // loop is parallel) and track the worst
                                // per-row relative loss
                                if (w[m] > 0 && q == q_prev) {
                                    zr_moves.fetch_add(1, std::memory_order_relaxed);
                                    const uint64_t frac = uint64_t(
                                        (w[m] / total) * 1e12);
                                    uint64_t expect = zr_max_frac.load(
                                        std::memory_order_relaxed);
                                    while (frac > expect &&
                                           !zr_max_frac.compare_exchange_weak(
                                               expect, frac,
                                               std::memory_order_relaxed)) {
                                    }
                                }
                                q_prev = q;
                            }
                            prep.rows16[base + 17] = 65535;
                        } else {
                            for (int m = 0; m < 18; m++) {
                                acc += w[m];
                                prep.rows32[base + m] =
                                    float(std::min(acc / total, 1.0));
                            }
                            prep.rows32[base + 17] = 1.0f;
                        }
                    }
                }
            });
        }
        // the max C value (the float overflow guard) - race free, after the pass
        c_max = std::max(c_max, *std::max_element(cs, cs + n));
    }
    LOG_ALL("prep: C dp done in", NowSec() - t_dp, "s - max C value:", c_max);
    if (c_max > 3.0e38) {
        LOG_CRITICAL("C overflows float range (max", c_max,
                     ") - the walk length / s_max is too large for float tables");
    }

    for (int s = 0; s <= config.s_max; s++) {
        prep.c_solved[s] = prep.c[size_t(s) * n + ComboIndex(0, 0)];
        LOG_ALL("prep: C[solved][", s, "] =", prep.c_solved[s]);
    }
    if (require_paths && prep.c_solved[config.s_max] <= 0) {
        LOG_CRITICAL("C[solved][", config.s_max, "] = 0 - no walk of length",
                     prep.dist_solved + config.s_max,
                     "from solved to X = (", config.x_slot, ",", int(config.x_sym),
                     ") exists; use --x_sym to pick a live endpoint (--check_x lists them)");
    }

    // ==================== the descent path + parity of X ====================
    {
        uint32_t slot = 0;
        uint8_t sym = 0;
        while (slot != config.x_slot || sym != config.x_sym) {
            const uint8_t d = prep.dist[ComboIndex(slot, sym)];
            bool advanced = false;
            for (int rot = 0; rot < kNumRot; rot++) {
                uint32_t nslot = slot;
                uint8_t nsym = sym;
                if (!corner::Rotate(nslot, nsym, uint8_t(rot))) {
                    continue;
                }
                if (prep.dist[ComboIndex(nslot, nsym)] == d - 1) {
                    prep.descent.push_back(uint8_t(rot));
                    slot = nslot;
                    sym = nsym;
                    advanced = true;
                    break;
                }
            }
            if (!advanced) {
                LOG_CRITICAL("the dist descent got stuck - inconsistent BFS table");
            }
        }
        if (int(prep.descent.size()) != prep.dist_solved) {
            LOG_CRITICAL("descent length", prep.descent.size(), "!= dist[solved]",
                         prep.dist_solved);
        }
        // every face move (rot < 12) is a 4-cycle on the corners (odd),
        // every slice move is even: the parity of the corner permutation
        // of X equals the face move count of any solved -> X path mod 2 -
        // and the edge permutation parity always equals it
        uint32_t face = 0;
        for (uint8_t rot : prep.descent) {
            face += rot < 12 ? 1u : 0u;
        }
        prep.parity_x = uint8_t(face & 1);
    }

    if (config.build_c_float) {
        prep.c_float.resize(stride);
        ParallelFor(stride, 65536, [&](uint64_t lo, uint64_t hi) {
            for (uint64_t i = lo; i < hi; i++) {
                prep.c_float[i] = float(prep.c[i]);
            }
        });
    }
    if (!config.keep_double_c) {
        prep.c.clear();
        prep.c.shrink_to_fit();
    }
    if (config.build_rows && config.row_bits == 16) {
        // the u16 quantization report: moves with positive true weight but
        // a zero u16 step are never sampled (an unsampleable-path floor);
        // zr_max_frac is the worst per-row relative loss (x 1e-12)
        prep.zero_rounded_moves = uint32_t(zr_moves.load());
        prep.zero_rounded_mass =
            double(zr_max_frac.load()) * 1e-12;
        LOG_ALL("prep: zero-rounded moves:", prep.zero_rounded_moves,
                "- worst per-row relative loss:", prep.zero_rounded_mass);
    }
    BuildRenumbering(prep);
    LOG_ALL("prep: done in", NowSec() - t0, "s");
}


// ==================== the prep cache ====================

namespace {
constexpr char kCacheMagic[4] = {'E', 'C', 'P', 'C'};
constexpr uint32_t kCacheVersion = 1;

struct CacheHeader {
    char magic[4];
    uint32_t version;
    uint32_t x_slot;
    uint32_t x_sym;
    int32_t s_max;
    uint32_t flags;  // bit0: c_float, bit1: rows16, bit2: rows32
    uint32_t reserved;
};

uint32_t CacheFlags(const PrepConfig& config) {
    uint32_t flags = 0;
    if (config.build_c_float) {
        flags |= 1u;
    }
    if (config.build_rows && config.row_bits == 16) {
        flags |= 2u;
    }
    if (config.build_rows && config.row_bits == 32) {
        flags |= 4u;
    }
    return flags;
}
}  // namespace


bool LoadPrepCache(Prep& prep, const PrepConfig& config, const std::string& path) {
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) {
        return false;
    }
    bool ok = false;
    do {
        CacheHeader header{};
        if (std::fread(&header, sizeof(header), 1, file) != 1) {
            break;
        }
        if (std::memcmp(header.magic, kCacheMagic, 4) != 0 ||
            header.version != kCacheVersion || header.x_slot != config.x_slot ||
            header.x_sym != config.x_sym || header.s_max != config.s_max ||
            header.flags != CacheFlags(config)) {
            break;
        }
        // the scalars (always stored)
        struct Scalars {
            int32_t dist_solved;
            int32_t max_level;
            uint32_t visited;
            uint32_t parity_x;
            uint32_t descent_len;
            double c_solved[8];
        } scalars{};
        if (std::fread(&scalars, sizeof(scalars), 1, file) != 1) {
            break;
        }
        const uint32_t n = corner::kNumSlots * corner::kNumSym;
        const size_t stride = size_t(config.s_max + 1) * n;
        prep = Prep{};
        prep.x_slot = config.x_slot;
        prep.x_sym = config.x_sym;
        prep.s_max = config.s_max;
        prep.dist.resize(n);
        if (std::fread(prep.dist.data(), 1, n, file) != n) {
            break;
        }
        if (header.flags & 1u) {
            prep.c_float.resize(stride);
            if (std::fread(prep.c_float.data(), sizeof(float), stride, file) != stride) {
                break;
            }
        }
        if (header.flags & 2u) {
            prep.rows16.resize(stride * 18);
            if (std::fread(prep.rows16.data(), sizeof(uint16_t), stride * 18, file) !=
                stride * 18) {
                break;
            }
        }
        if (header.flags & 4u) {
            prep.rows32.resize(stride * 18);
            if (std::fread(prep.rows32.data(), sizeof(float), stride * 18, file) !=
                stride * 18) {
                break;
            }
        }
        prep.dist_solved = scalars.dist_solved;
        prep.max_level = scalars.max_level;
        prep.visited = scalars.visited;
        prep.parity_x = uint8_t(scalars.parity_x);
        prep.descent.resize(scalars.descent_len);
        if (std::fread(prep.descent.data(), 1, scalars.descent_len, file) !=
            scalars.descent_len) {
            break;
        }
        for (int s = 0; s <= config.s_max; s++) {
            prep.c_solved[s] = scalars.c_solved[s];
        }
        ok = true;
    } while (false);
    std::fclose(file);
    if (ok) {
        // the renumbering is derived data (a BFS from solved + the dist
        // filter) - never cached, always rebuilt on load
        BuildRenumbering(prep);
    }
    return ok;
}


void SavePrepCache(const Prep& prep, const std::string& path) {
    SaveFileAtomic("prep cache", path, [&](std::FILE* file) {
        CacheHeader header{};
        std::memcpy(header.magic, kCacheMagic, 4);
        header.version = kCacheVersion;
        header.x_slot = prep.x_slot;
        header.x_sym = prep.x_sym;
        header.s_max = prep.s_max;
        if (!prep.c_float.empty()) {
            header.flags |= 1u;
        }
        if (!prep.rows16.empty()) {
            header.flags |= 2u;
        }
        if (!prep.rows32.empty()) {
            header.flags |= 4u;
        }
        if (std::fwrite(&header, sizeof(header), 1, file) != 1) {
            return false;
        }
        struct Scalars {
            int32_t dist_solved;
            int32_t max_level;
            uint32_t visited;
            uint32_t parity_x;
            uint32_t descent_len;
            double c_solved[8];
        } scalars{};
        scalars.dist_solved = prep.dist_solved;
        scalars.max_level = prep.max_level;
        scalars.visited = uint32_t(prep.visited);
        scalars.parity_x = prep.parity_x;
        scalars.descent_len = uint32_t(prep.descent.size());
        for (int s = 0; s < 8; s++) {
            scalars.c_solved[s] = s <= prep.s_max ? prep.c_solved[s] : 0.0;
        }
        if (std::fwrite(&scalars, sizeof(scalars), 1, file) != 1) {
            return false;
        }
        if (std::fwrite(prep.dist.data(), 1, prep.dist.size(), file) !=
            prep.dist.size()) {
            return false;
        }
        if (!prep.c_float.empty() &&
            std::fwrite(prep.c_float.data(), sizeof(float), prep.c_float.size(), file) !=
                prep.c_float.size()) {
            return false;
        }
        if (!prep.rows16.empty() &&
            std::fwrite(prep.rows16.data(), sizeof(uint16_t), prep.rows16.size(),
                        file) != prep.rows16.size()) {
            return false;
        }
        if (!prep.rows32.empty() &&
            std::fwrite(prep.rows32.data(), sizeof(float), prep.rows32.size(), file) !=
                prep.rows32.size()) {
            return false;
        }
        if (std::fwrite(prep.descent.data(), 1, prep.descent.size(), file) !=
            prep.descent.size()) {
            return false;
        }
        return true;
    });
}

}  // namespace edgecov
