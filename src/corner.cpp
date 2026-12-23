#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <numeric>
#include <queue>
#include <set>
#include <thread>
#include <unistd.h>
#include <vector>

#include "corner.hpp"
#include "logger.hpp"
#include "piece_geometry.hpp"
#include "rotation.hpp"
#include "utils.hpp"


namespace corner {

// ==================== the module: the final tables =========================
//
// The corner part of the search state is ONE PAIR (slot, sym), 24 bits: the
// slot is a dense id over the REACHABLE (position class, frame orientation)
// pairs - kNumSlots slots for the 11,382,336 reachable raw states
// (11,382,336/6 + 1.3% stabilizer splitting) - and sym is the witness: the
// raw state is the sym^-1-conjugation of the class representative with the
// stored orientation as its frame code.
//
// Rotate: conj_rot (108 B) -> slot_move[slot][conj rot] (132 MiB:
// kIllegalMove if illegal, else next slot | change id) -> sym_change
// (tiny: the new witness and the stabilizer element h). The orientation
// transition is FOLDED into slot_move - there is no orientation table.
// slot_image[next][h] (44 MiB) is touched only when h != 0: successors in
// one of the 208 classes with a nontrivial stabilizer, ~3% of transitions
// (R t R^-1 leaves the 6-group, so the exact successor slot depends on the
// witness; the correction is the T_h image of the canonical successor).
//
// GetHeuristic: the word layout of the previous module - bits 0..7 the
// heuristic value, 2 bits per rotation (3 illegal / 2 worse / 1 same /
// 0 better) - indexed by (slot, sym) because the better/same/worse codes
// are member dependent (orbit mates agree only ~50%) while value and
// legality are not.

std::vector<std::array<uint32_t, kNumRot>> slot_move;   // [slot][conj rot]
std::vector<std::array<uint32_t, kNumSym>> slot_image;  // [slot][h]
std::vector<uint64_t> word;                             // [slot*kNumSym + sym]
std::vector<uint8_t> conj_rot;                          // [sym*kNumRot + rot]
std::vector<uint8_t> sym_change;                        // [change*kNumSym + sym]
uint8_t sym_change_cnt = 0;

// [pos*kNumOrient + orient] -> (slot << 3) | sym, kIllegalMove if the raw
// state is not reachable (bandaged). Filled by the module build and written
// to its own precomputation file; only the user input conversion reads it,
// so it is loaded lazily (the search never touches it). The flat form
// exists only during the build and the file io - in memory it is kept as
// the compact sorted (idx, value) pair below (the wasm heap is too tight
// for the 352 MB flat table to stay resident).
std::vector<uint32_t> raw_to_state;

// [slot*6 + sym] -> (slot' << 3) | sym': the encoding of the raw state
// sym^-1 . R_slot . sym (R_slot = the witness-0 raw state of the slot).
// The identity on live (slot, sym) combos, the reachable escape for the
// phantom combos. Built with the module and saved to its own file; the
// joint module's heuristic generation reads it and frees it.
std::vector<uint32_t> conj_state;


uint64_t GetHeuristic(uint32_t slot, uint8_t sym) {
    return word[size_t(slot)*kNumSym + sym];
}


// 3 lookups: conj_rot and sym_change are tiny; slot_image fires only for
// stabilizer-class successors (~3% of transitions)
bool Rotate(uint32_t& slot, uint8_t& sym, uint8_t rot) {
    rot = conj_rot[size_t(sym)*kNumRot + rot];
    const uint32_t packed = slot_move[slot][rot];
    if (packed == kIllegalMove) {
        return false;
    }
    const uint32_t next = packed & kSlotIdMask;
    const uint8_t sh = sym_change[size_t((packed >> 22) & 31)*kNumSym + sym];
    sym = uint8_t(sh & 7);
    const uint8_t h = uint8_t(sh >> 3);
    slot = h != 0 ? slot_image[next][h] : next;
    return true;
}


// lazy load for partial regenerations (corner tables from files, joint
// heuristic regenerated - the joint module's generation reads conj_state)
void EnsureConjState() {
    if (!conj_state.empty()) {
        return;
    }
    if (no_file_io) {
        LOG_CRITICAL("Corner Conj State table was not generated");
    }
    const std::string path = GetFilePath("corner_conj_state.bin");
    std::FILE* read_file = std::fopen(path.c_str(), "rb");
    if (!read_file) {
        LOG_CRITICAL("cannot open", path, "- delete the precomputation files to regenerate them");
    }
    conj_state.resize(size_t(kNumSlots)*kNumSym);
    if (std::fread(conj_state.data(), sizeof(uint32_t), conj_state.size(), read_file) != conj_state.size()) {
        LOG_CRITICAL("was not able to read file", path);
    }
    std::fclose(read_file);
}


// ============================ the build =====================================
//
// 1. the 6 positive permutation matrices (S3 - the symmetries that preserve
//    the corner piece inventory), the conjugated rotations sRs^-1.
// 2. legality from the split coordinates: the (home, slot, marker digit)
//    -> protrusion table (192 entries; the 8th orientation digit is
//    recovered from a learned orientation-vector map).
// 3. the 6828 position classes (orbit-minimum lehmer code), first-writer
//    witnesses, the chi bits, and the reduced rotation machinery
//    (position_change / symmetry_change / frame_change).
// 4. the raw transition tables.
// 5. the member-carrying BFS over all 11,382,336 raw reachable states,
//    marking slots with their distances (member carrying is required:
//    canonical expansion like edge.cpp would be incomplete here).
// 6. the final tables: slot_move (the canonical member's transition,
//    legality, the witness change), slot_image, word (via the final
//    Rotate), raw_to_state.
// 7. conj_state: the witness-conjugated rep encodings (the joint module's
//    orbit derivation reads them for the phantom (slot, sym) combos).
//
// Only the member-carrying BFS (5) is sequential on purpose: the slot ids
// are assigned in BFS discovery order, so parallelization would have to
// reproduce that order exactly to keep the precomputation bit-identical.
// Everything else is parallel (a small ParallelFor): the legality bitmap
// (IsLegalSplit is pure in (pos, orient) - the BFS and the slot table
// loop read precomputed bits), the slot tables (two passes: the witness
// change ids are assigned by first occurrence in the sequential (id, rot)
// scan order, reproduced by taking the minimum occurrence per distinct
// change), the word and conj_state loops (independent per entry).

namespace {

constexpr uint16_t kNumClasses = 6828; // 8!/5.905
constexpr uint32_t kChiDim = 256;      // per-slot chi bits (even parity)
constexpr uint32_t kFrameStride = kNumSym*kChiDim;
constexpr uint32_t kExpectedReachable = 11382336;


int Det3(const Mat3i& m) {
    return m[0][0]*(m[1][1]*m[2][2] - m[1][2]*m[2][1])
         - m[0][1]*(m[1][0]*m[2][2] - m[1][2]*m[2][0])
         + m[0][2]*(m[1][0]*m[2][1] - m[1][1]*m[2][0]);
}


int AxisOf(const Vec3i& v) {
    for (int a = 0; a < 3; a++) {
        if (v[a] != 0) {
            return a;
        }
    }
    return 0;
}


Vec3i AxisVec(int axis) {
    Vec3i v{};
    v[axis] = 1;
    return v;
}


// the inverse of PosPermToLehmerPos: at step i pick the (rest / (7-i)!)-th
// smallest remaining element (the digit is the INDEX into avail, not the
// value - avail no longer satisfies avail[j]==j after the first removal)
std::array<uint8_t, kNumCorners> DecodePerm8(uint16_t lehmer) {
    std::array<uint8_t, kNumCorners> perm{};
    std::array<uint8_t, kNumCorners> avail{};
    std::iota(avail.begin(), avail.end(), 0);
    int rest = lehmer;
    for (int i = 0; i < kNumCorners; i++) {
        int f = 1;
        for (int j = 2; j <= kNumCorners - 1 - i; j++) {
            f *= j;
        }
        const int d = rest / f;
        rest %= f;
        perm[i] = avail[d];
        for (int j = d; j + 1 < kNumCorners; j++) {
            avail[j] = avail[j + 1];
        }
    }
    return perm;
}


// order-independent build steps run through this (the output never depends
// on the chunking)
template <class F>
void ParallelFor(uint64_t items, uint64_t chunk, F&& fn) {
    const uint64_t num_chunks = (items + chunk - 1) / chunk;
    const int t = int(std::min<uint64_t>(std::thread::hardware_concurrency(),
                                          num_chunks));
    std::atomic<uint64_t> next{0};
    std::vector<std::jthread> pool;
    for (int i = 0; i < t; i++) {
        pool.emplace_back([&] {
            for (;;) {
                const uint64_t c = next.fetch_add(1, std::memory_order_relaxed);
                if (c >= num_chunks) {
                    return;
                }
                fn(c * chunk, std::min(items, c * chunk + chunk));
            }
        });
    }
    pool.clear();
}


struct ModuleBuild {
    // piece data
    std::map<Vec3i, uint8_t, std::greater<>> xyz_to_idx_pos;
    std::array<Vec3i, kNumCorners> idx_to_xyz_pos{};
    std::array<Vec3i, kNumCorners> idx_neg_home{};
    std::array<std::array<uint8_t, kNumCorners>, kNumRot> idx_piece_rot{};
    // the group
    std::array<Mat3i, kNumSym> sym_mat{};
    std::array<std::array<uint8_t, kNumSym>, kNumSym> sym_mul{};
    std::array<uint8_t, kNumSym> sym_inv{};
    std::array<std::array<uint8_t, kNumCorners>, kNumSym> sym_piece{};
    std::array<std::array<uint8_t, kNumRot>, kNumSym> conj_rot_arr{};
    // split-coordinate legality
    std::array<std::array<std::array<Vec3i, 3>, kNumCorners>, kNumCorners> protrusion_of{};
    std::array<std::array<uint8_t, kNumCorners>, kNumOrient> orient_digits{};
    // the reduced rotation machinery
    std::vector<uint16_t> lehmer_to_class;
    std::vector<uint8_t> lehmer_to_sym;
    std::vector<uint8_t> pos_to_chi;
    std::vector<uint16_t> class_rep;
    std::vector<uint8_t> class_chi;
    std::vector<std::vector<uint8_t>> class_stab;
    std::vector<std::array<uint32_t, kNumRot>> position_change;
    std::vector<uint8_t> symmetry_change;
    std::vector<uint16_t> frame_change;
    // the raw tables
    std::vector<std::array<uint16_t, kNumRot>> raw_pos_change;
    std::vector<std::array<uint16_t, kNumRot>> raw_orient_change;
    // the slots
    std::vector<uint32_t> slot_id;      // (class*2187 + orient) -> dense id
    std::vector<uint8_t> slot_value;
    std::vector<uint16_t> slot_class_of;
    std::vector<uint16_t> slot_orient_of;
    std::vector<uint32_t> valid_pairs;  // (slot << 3) | sym, one per raw state

    std::array<uint8_t, kNumCorners> ConjugatePosition(
            const std::array<uint8_t, kNumCorners>& perm, uint8_t element) const {
        std::array<uint8_t, kNumCorners> res{};
        for (int i = 0; i < kNumCorners; i++) {
            res[sym_piece[element][i]] = sym_piece[element][perm[i]];
        }
        return res;
    }

    uint16_t FrameChange(uint16_t orient, uint8_t element, uint8_t chi) const {
        return frame_change[size_t(orient)*kFrameStride + element*kChiDim + chi];
    }

    // legality of the config with raw (pos, orient): per slot, the
    // protrusion from (home of the piece at the slot, slot, digit at the
    // slot) - the split coordinates determine the placement
    bool IsLegalSplit(uint16_t pos, uint16_t orient) const {
        const std::array<uint8_t, kNumCorners> perm = DecodePerm8(pos);
        std::array<uint8_t, kNumCorners> piece_at_slot{};
        for (int piece = 0; piece < kNumCorners; piece++) {
            piece_at_slot[perm[piece]] = uint8_t(piece);
        }
        const std::array<uint8_t, kNumCorners>& digits = orient_digits[orient];
        std::array<Vec3i, kNumCorners> prot{};
        for (int t = 0; t < kNumCorners; t++) {
            prot[t] = protrusion_of[piece_at_slot[t]][t][digits[t]];
        }
        // the protrusion collision check (same as the previous module)
        std::array<std::array<std::array<std::array<int, 3>, 3>, 3>, 2> protrusion_cnt{};
        for (int i = 0; i < kNumCorners; i++) {
            Vec3i xyz_pos = idx_to_xyz_pos[i];
            for (int j = 0; j < 3; j++) {
                if (prot[i][j] == 0) {
                    continue;
                }
                std::array<int, 2> dir1 = {xyz_pos[(j+1)%3]+1, 1};
                std::array<int, 2> dir2 = {xyz_pos[(j+2)%3]+1, 1};
                for (int cnt1 = 0; cnt1 <= int(prot[i][(j+1)%3]==0); cnt1++) {
                    for (int cnt2 = 0; cnt2 <= int(prot[i][(j+2)%3]==0); cnt2++) {
                        protrusion_cnt[int(prot[i][j]>0)][j][dir1[cnt1]][dir2[cnt2]]++;
                    }
                }
            }
        }
        return std::count_if(protrusion_cnt.front().front().front().begin(),
                             protrusion_cnt.back().back().back().end(),
                             [](int elm){return elm > 1;}) == 0;
    }

    void Run(const piece_geometry::CornerPositionData& data) {
        auto profile_t0 = std::chrono::steady_clock::now();
        auto StageTime = [&](const char* tag) {
            const auto t1 = std::chrono::steady_clock::now();
            LOG_EXTRA("Corner stage", tag, "took",
                      std::chrono::duration_cast<std::chrono::milliseconds>(t1 - profile_t0).count(), "ms, heap",
                      uint64_t(reinterpret_cast<uintptr_t>(sbrk(0))));
            profile_t0 = t1;
        };
        // ---- stage 1: rotations, corner data, the group ----
        xyz_to_idx_pos = data.xyz_to_idx_pos;
        idx_to_xyz_pos = data.idx_to_xyz_pos;
        idx_piece_rot = data.idx_piece_rot;
        for (int p = 0; p < kNumCorners; p++) {
            for (int c = 0; c < 3; c++) {
                idx_neg_home[p][c] = std::min(idx_to_xyz_pos[p][c], 0);
            }
        }
        {
            Mat3i identity = {};
            identity[0][0] = identity[1][1] = identity[2][2] = 1;
            Mat3i plane = {{{1, 0, 0}, {0, 0, 1}, {0, 1, 0}}};  // swaps y and z
            Mat3i cycle = {{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}};   // 3-cycles the axes
            Mat3i cur_plane = identity;
            for (int i = 0; i < 2; i++) {
                Mat3i cur_cycle = identity;
                for (int j = 0; j < 3; j++) {
                    sym_mat[i*3+j] = MatMul(cur_cycle, cur_plane);
                    cur_cycle = MatMul(cur_cycle, cycle);
                }
                cur_plane = MatMul(cur_plane, plane);
            }
            std::array<Mat3i, 48> mats{};
            std::map<Mat3i, uint8_t> mat_map;
            piece_geometry::InitMatSym(mats, mat_map);
            std::map<Mat3i, uint8_t> my_index;
            for (int s = 0; s < kNumSym; s++) {
                if (MatMul(sym_mat[s], MatTrans(sym_mat[s])) != identity) {
                    LOG_CRITICAL("corner symmetry not orthogonal");
                }
                for (const auto& row : sym_mat[s]) {
                    for (int e : row) {
                        if (e < 0) {
                            LOG_CRITICAL("corner symmetry not a positive permutation matrix");
                        }
                    }
                }
                my_index[sym_mat[s]] = uint8_t(s);
            }
            for (int i = 0; i < kNumSym; i++) {
                for (int j = 0; j < kNumSym; j++) {
                    auto it = my_index.find(MatMul(sym_mat[i], sym_mat[j]));
                    if (it == my_index.end()) {
                        LOG_CRITICAL("corner symmetry group not closed");
                    }
                    sym_mul[i][j] = it->second;
                }
                sym_inv[i] = my_index[MatTrans(sym_mat[i])];
            }
            for (int s = 0; s < kNumSym; s++) {
                for (int p = 0; p < kNumCorners; p++) {
                    sym_piece[s][p] = xyz_to_idx_pos[MatVecMul(sym_mat[s], idx_to_xyz_pos[p])];
                }
                // slot 7 (home (-1,-1,-1)) is fixed by every positive
                // permutation matrix - required by the frame transform
                if (sym_piece[s][kNumCorners-1] != kNumCorners-1) {
                    LOG_CRITICAL("corner slot 7 not fixed by the symmetry group");
                }
            }
            for (int s = 0; s < kNumSym; s++) {
                for (int rot = 0; rot < kNumRot; rot++) {
                    Mat3i conj = MatMul(sym_mat[s],
                                        MatMul(idx_to_rot_rep[rot].matrix, MatTrans(sym_mat[s])));
                    auto it = mat_to_rot_rep.find({conj, idx_to_rot_rep[rot].activate});
                    if (it == mat_to_rot_rep.end()) {
                        LOG_CRITICAL("conjugated corner rotation missing");
                    }
                    conj_rot_arr[s][rot] = it->second.index;
                }
            }
        }

        // ---- stage 2: legality from the split coordinates ----
        {
            // the 8th orientation digit (learned via the orientation BFS:
            // the reachable set has exactly one 8-digit vector per code)
            std::array<uint8_t, kNumOrient> learned_v7{};
            {
                std::set<std::array<uint8_t, kNumCorners>> seen;
                std::queue<std::array<uint8_t, kNumCorners>> bfs;
                std::array<uint8_t, kNumCorners> init{};
                bfs.push(init);
                seen.insert(init);
                while (!bfs.empty()) {
                    std::array<uint8_t, kNumCorners> v = bfs.front();
                    bfs.pop();
                    for (int rot = 0; rot < kNumRot; rot++) {
                        std::array<uint8_t, kNumCorners> nv{};
                        for (int i = 0; i < kNumCorners; i++) {
                            if (idx_piece_rot[rot][i] == i) {
                                nv[i] = v[i];
                                continue;
                            }
                            nv[idx_piece_rot[rot][i]] = uint8_t(AxisOf(
                                piece_geometry::Vec3iAbs(
                                    MatVecMul(idx_to_rot_rep[rot].matrix, AxisVec(v[i])))));
                        }
                        if (seen.insert(nv).second) {
                            bfs.push(nv);
                        }
                    }
                }
                if (seen.size() != kNumOrient) {
                    LOG_CRITICAL("corner orientation BFS wrong size", uint32_t(seen.size()), "/", uint32_t(kNumOrient));
                }
                std::map<uint16_t, std::array<uint8_t, kNumCorners>> code_to_vec;
                for (const auto& v : seen) {
                    uint16_t code = 0;
                    for (int i = 0; i < kNumCorners - 1; i++) {
                        code = uint16_t(code*3 + v[i]);
                    }
                    auto [it, inserted] = code_to_vec.insert({code, v});
                    if (!inserted && it->second != v) {
                        LOG_CRITICAL("corner orientation code ambiguity");
                    }
                }
                if (code_to_vec.size() != kNumOrient) {
                    LOG_CRITICAL("corner orientation bijection wrong size", uint32_t(code_to_vec.size()), "/", uint32_t(kNumOrient));
                }
                for (const auto& [code, v] : code_to_vec) {
                    learned_v7[code] = v[kNumCorners - 1];
                }
            }
            // (home, slot, marker digit) -> protrusion: the 3 twists at any
            // (home, slot) give 3 distinct marker axes, so this is bijective
            std::array<Mat3i, 48> mats{};
            std::map<Mat3i, uint8_t> mat_map;
            piece_geometry::InitMatSym(mats, mat_map);
            for (int h = 0; h < kNumCorners; h++) {
                for (int t = 0; t < kNumCorners; t++) {
                    std::array<bool, 3> filled{};
                    for (const Mat3i& m : mats) {
                        if (Det3(m) != 1 || MatVecMul(m, idx_to_xyz_pos[h]) != idx_to_xyz_pos[t]) {
                            continue;
                        }
                        filled[AxisOf(MatVecMul(m, Vec3i{1, 0, 0}))] = true;
                        protrusion_of[h][t][AxisOf(MatVecMul(m, Vec3i{1, 0, 0}))] =
                            MatVecMul(m, idx_neg_home[h]);
                    }
                    if (!filled[0] || !filled[1] || !filled[2]) {
                        LOG_CRITICAL("corner placement table not bijective");
                    }
                }
            }
            for (uint16_t o = 0; o < kNumOrient; o++) {
                uint16_t code = o;
                for (int t = kNumCorners - 2; t >= 0; t--) {
                    orient_digits[o][t] = uint8_t(code % 3);
                    code /= 3;
                }
                orient_digits[o][kNumCorners - 1] = learned_v7[o];
            }
        }

        // ---- stage 3: the classes + the reduced rotation machinery ----
        std::array<std::array<uint8_t, 3>, kNumSym> sym_axis{};
        std::array<std::array<uint8_t, kNumCorners>, kNumSym> sym_piece_inv{};
        std::array<uint8_t, kNumSym> sym_x_source{};
        for (int s = 0; s < kNumSym; s++) {
            for (int a = 0; a < 3; a++) {
                for (int b = 0; b < 3; b++) {
                    if (sym_mat[s][b][a] != 0) {
                        sym_axis[s][a] = uint8_t(b);
                    }
                }
            }
            for (int a = 0; a < 3; a++) {
                if (sym_axis[s][a] == 0) {
                    sym_x_source[s] = uint8_t(a);
                }
            }
            for (int i = 0; i < kNumCorners; i++) {
                sym_piece_inv[s][sym_piece[s][i]] = uint8_t(i);
            }
        }
        {
            std::vector<uint16_t> orbit_min(kNumPos);
            lehmer_to_class.assign(kNumPos, 0);
            lehmer_to_sym.assign(kNumPos, 0);
            pos_to_chi.assign(kNumPos, 0);
            for (uint16_t p = 0; p < kNumPos; p++) {
                std::array<uint8_t, kNumCorners> perm = DecodePerm8(p);
                uint16_t best = p;
                for (int s = 0; s < kNumSym; s++) {
                    best = std::min(best, piece_geometry::PosPermToLehmerPos(
                                              ConjugatePosition(perm, uint8_t(s))));
                }
                orbit_min[p] = best;
                for (int s = 0; s < kNumSym; s++) {
                    if (piece_geometry::PosPermToLehmerPos(ConjugatePosition(perm, uint8_t(s)))
                        == best) {
                        lehmer_to_sym[p] = uint8_t(s);
                        break;
                    }
                }
                std::array<uint8_t, kNumCorners> piece_at_slot{};
                for (int piece = 0; piece < kNumCorners; piece++) {
                    piece_at_slot[perm[piece]] = uint8_t(piece);
                }
                uint8_t chi = 0;
                for (int t = 0; t < kNumCorners; t++) {
                    const Vec3i& slot = idx_to_xyz_pos[t];
                    const Vec3i& home = idx_to_xyz_pos[piece_at_slot[t]];
                    if (slot[0]*slot[1]*slot[2]*home[0]*home[1]*home[2] < 0) {
                        chi |= uint8_t(1 << t);
                    }
                }
                pos_to_chi[p] = chi;
            }
            std::vector<uint16_t> sorted_min(orbit_min);
            std::sort(sorted_min.begin(), sorted_min.end());
            sorted_min.erase(std::unique(sorted_min.begin(), sorted_min.end()), sorted_min.end());
            class_rep = sorted_min;
            if (class_rep.size() != kNumClasses) {
                LOG_CRITICAL("corner class count", uint32_t(class_rep.size()), "/", uint32_t(kNumClasses));
            }
            std::map<uint16_t, uint16_t> min_to_class;
            for (uint16_t c = 0; c < kNumClasses; c++) {
                min_to_class[class_rep[c]] = c;
            }
            for (uint16_t p = 0; p < kNumPos; p++) {
                lehmer_to_class[p] = min_to_class[orbit_min[p]];
            }
            class_chi.assign(kNumClasses, 0);
            class_stab.assign(kNumClasses, {});
            for (uint16_t c = 0; c < kNumClasses; c++) {
                class_chi[c] = pos_to_chi[class_rep[c]];
                std::array<uint8_t, kNumCorners> rep = DecodePerm8(class_rep[c]);
                for (int s = 0; s < kNumSym; s++) {
                    if (piece_geometry::PosPermToLehmerPos(ConjugatePosition(rep, uint8_t(s)))
                        == class_rep[c]) {
                        class_stab[c].push_back(uint8_t(s));
                    }
                }
            }
        }
        {
            // position_change[c][rot] = (next class | witness << 13 | chi << 16)
            position_change.assign(kNumClasses, {});
            for (uint16_t c = 0; c < kNumClasses; c++) {
                std::array<uint8_t, kNumCorners> rep = DecodePerm8(class_rep[c]);
                for (int rot = 0; rot < kNumRot; rot++) {
                    std::array<uint8_t, kNumCorners> succ{};
                    for (int piece = 0; piece < kNumCorners; piece++) {
                        succ[piece] = idx_piece_rot[rot][rep[piece]];
                    }
                    const uint16_t succ_lehmer = piece_geometry::PosPermToLehmerPos(succ);
                    position_change[c][rot] = lehmer_to_class[succ_lehmer]
                        | (uint32_t(lehmer_to_sym[succ_lehmer]) << 13)
                        | (uint32_t(pos_to_chi[succ_lehmer]) << 16);
                }
            }
            // symmetry_change[c][u][s] = (canonical new witness | rel << 3)
            symmetry_change.assign(size_t(kNumClasses)*kNumSym*kNumSym, 0);
            for (uint16_t c = 0; c < kNumClasses; c++) {
                for (int u = 0; u < kNumSym; u++) {
                    for (int s = 0; s < kNumSym; s++) {
                        uint8_t s_new = sym_mul[u][s];
                        uint8_t s_canon = s_new;
                        for (uint8_t h : class_stab[c]) {
                            s_canon = std::min(s_canon, sym_mul[h][s_new]);
                        }
                        const uint8_t rel = sym_mul[s_canon][sym_inv[s]];
                        symmetry_change[size_t(c)*kNumSym*kNumSym + u*kNumSym + s] =
                            uint8_t(s_canon | (rel << 3));
                    }
                }
            }
            // frame_change[o][element][chi]: the element-application transform
            // z'[pi(t)] = sym_axis[e][( z[t] + chi_t * a_e ) mod 3]
            frame_change.assign(size_t(kNumOrient)*kFrameStride, 0);
            for (int g = 0; g < kNumSym; g++) {
                const uint8_t a_g = sym_x_source[g];
                for (uint16_t o = 0; o < kNumOrient; o++) {
                    const std::array<uint8_t, kNumCorners>& digits = orient_digits[o];
                    for (uint32_t chi = 0; chi < kChiDim; chi++) {
                        std::array<uint8_t, kNumCorners> nv{};
                        for (int u = 0; u < kNumCorners - 1; u++) {
                            const int t = sym_piece_inv[g][u];
                            const int off = ((chi >> t) & 1) != 0 ? (3 - a_g) % 3 : a_g;
                            nv[u] = sym_axis[g][(digits[t] + off) % 3];
                        }
                        uint16_t code = 0;
                        for (int u = 0; u < kNumCorners - 1; u++) {
                            code = uint16_t(code*3 + nv[u]);
                        }
                        frame_change[size_t(o)*kFrameStride + g*kChiDim + chi] = code;
                    }
                }
            }
        }

        // ---- stage 4: the raw tables ----
        {
            raw_pos_change.assign(kNumPos, {});
            std::array<uint8_t, kNumCorners> perm{};
            std::iota(perm.begin(), perm.end(), 0);
            uint16_t lehmer = 0;
            do {
                for (int rot = 0; rot < kNumRot; rot++) {
                    std::array<uint8_t, kNumCorners> next = perm;
                    for (uint8_t& p : next) {
                        p = idx_piece_rot[rot][p];
                    }
                    raw_pos_change[lehmer][rot] = piece_geometry::PosPermToLehmerPos(next);
                }
                lehmer++;
            } while (std::next_permutation(perm.begin(), perm.end()));

            raw_orient_change.assign(kNumOrient, {});
            std::map<Vec3i, uint8_t> xyz_to_idx_orient = {{{1, 0, 0}, 0}, {{0, 1, 0}, 1},
                                                           {{0, 0, 1}, 2}};
            std::set<uint16_t> visited;
            std::queue<std::array<Vec3i, kNumCorners>> bfs;
            std::array<Vec3i, kNumCorners> init{};
            init.fill({1, 0, 0});
            bfs.push(init);
            visited.insert(piece_geometry::OrientPermToLehmerOrient(xyz_to_idx_orient, init));
            while (!bfs.empty()) {
                std::array<Vec3i, kNumCorners> orient_perm = bfs.front();
                bfs.pop();
                const uint16_t lehmer_o =
                    piece_geometry::OrientPermToLehmerOrient(xyz_to_idx_orient, orient_perm);
                for (int rot = 0; rot < kNumRot; rot++) {
                    std::array<Vec3i, kNumCorners> next{};
                    for (int i = 0; i < kNumCorners; i++) {
                        if (idx_piece_rot[rot][i] == i) {
                            next[i] = orient_perm[i];
                            continue;
                        }
                        next[idx_piece_rot[rot][i]] = piece_geometry::Vec3iAbs(
                            MatVecMul(idx_to_rot_rep[rot].matrix, orient_perm[i]));
                    }
                    const uint16_t next_lehmer =
                        piece_geometry::OrientPermToLehmerOrient(xyz_to_idx_orient, next);
                    raw_orient_change[lehmer_o][rot] = next_lehmer;
                    if (visited.insert(next_lehmer).second) {
                        bfs.push(next);
                    }
                }
            }
            if (visited.size() != kNumOrient) {
                LOG_CRITICAL("raw corner orientation BFS wrong size", uint32_t(visited.size()), "/", uint32_t(kNumOrient));
            }
        }

        StageTime("raw tables");
        // ---- stage 4b: the split legality as a bitmap ----
        // IsLegalSplit is pure in (pos, orient); the BFS and the slot_move
        // loop below read the precomputed bits instead of running the
        // protrusion check ~48M times (chunk boundaries stay word aligned:
        // 2187 odd * 64 positions is a multiple of 64)
        std::vector<uint64_t> legal_bits((size_t(kNumPos)*kNumOrient + 63) / 64, 0);
        ParallelFor(kNumPos, 512, [&](uint64_t lo, uint64_t hi) {
            for (uint64_t pos = lo; pos < hi; pos++) {
                for (uint16_t o = 0; o < kNumOrient; o++) {
                    if (IsLegalSplit(uint16_t(pos), o)) {
                        const uint64_t bit = pos*kNumOrient + o;
                        legal_bits[bit >> 6] |= 1ull << (bit & 63);
                    }
                }
            }
        });
        StageTime("legality bitmap");
        // ---- stage 5: the member-carrying BFS over the raw states ----
        // (R t R^-1 leaves the 6-group, so the successor slot depends on
        // the member - canonical expansion would be incomplete)
        {
            slot_id.assign(size_t(kNumClasses)*kNumOrient, kIllegalMove);
            raw_to_state.assign(size_t(kNumPos)*kNumOrient, kIllegalMove);
            std::vector<uint64_t> visited((size_t(kNumPos)*kNumOrient + 63) / 64, 0);
            valid_pairs.reserve(kExpectedReachable);
            uint32_t num_slots = 0;
            auto MarkSlot = [&](uint16_t pos, uint16_t orient, uint8_t depth) -> uint32_t {
                const uint16_t c = lehmer_to_class[pos];
                const uint8_t s = lehmer_to_sym[pos];
                const uint16_t o = FrameChange(orient, s, pos_to_chi[pos]);
                const uint32_t key = uint32_t(c)*kNumOrient + o;
                if (slot_id[key] == kIllegalMove) {
                    slot_id[key] = num_slots++;
                    slot_value.push_back(depth);
                    slot_class_of.push_back(c);
                    slot_orient_of.push_back(o);
                }
                else if (slot_value[slot_id[key]] != depth) {
                    LOG_CRITICAL("corner slot fiber depth mismatch");
                }
                return slot_id[key];
            };
            std::vector<uint32_t> frontier = {0};  // (pos << 16) | orient
            visited[0] = 1;
            const uint32_t solved = MarkSlot(0, 0, 0);
            raw_to_state[0] = solved << 3;
            valid_pairs.push_back(solved << 3);
            uint64_t visited_cnt = 1;
            uint8_t depth = 0;
            while (!frontier.empty()) {
                LOG_EXTRA("Corner Depth", uint32_t(depth), ":", frontier.size());
                std::vector<uint32_t> next_frontier;
                for (uint32_t st : frontier) {
                    const uint16_t pos = uint16_t(st >> 16);
                    const uint16_t orient = uint16_t(st & 0xFFFF);
                    for (int rot = 0; rot < kNumRot; rot++) {
                        const uint16_t np = raw_pos_change[pos][rot];
                        const uint16_t no = raw_orient_change[orient][rot];
                        const uint32_t idx = uint32_t(np)*kNumOrient + no;
                        if ((visited[idx >> 6] >> (idx & 63)) & 1) {
                            continue;
                        }
                        visited[idx >> 6] |= 1ull << (idx & 63);
                        if (!((legal_bits[idx >> 6] >> (idx & 63)) & 1)) {
                            continue;
                        }
                        visited_cnt++;
                        const uint32_t id = MarkSlot(np, no, uint8_t(depth + 1));
                        raw_to_state[idx] = (id << 3) | lehmer_to_sym[np];
                        valid_pairs.push_back((id << 3) | lehmer_to_sym[np]);
                        next_frontier.push_back((uint32_t(np) << 16) | no);
                    }
                }
                frontier = std::move(next_frontier);
                depth++;
            }
            if (visited_cnt != kExpectedReachable) {
                LOG_CRITICAL("corner reachable state count", uint64_t(visited_cnt), "/", uint64_t(kExpectedReachable));
            }
            if (num_slots != kNumSlots) {
                LOG_CRITICAL("corner slot count", num_slots, "/", kNumSlots);
            }
            if (solved != 0) {
                LOG_CRITICAL("the solved corner state did not get the slot id 0");
            }
            LOG_EXTRA("Legal Corner Position Count:", uint64_t(visited_cnt));
        }
        StageTime("member BFS");

        // ---- stage 6: the final tables ----
        {
            const uint32_t num_slots = uint32_t(slot_value.size());
            slot_move.assign(num_slots, {});
            slot_image.assign(num_slots, {});
            sym_change_cnt = 0;
            // the witness change, deduplicated over (u, vector):
            // (new witness | h << 3) with h = rel * u^-1 in the successor
            // class's stabilizer
            auto ChangeVec = [&](uint16_t c2, uint8_t u) {
                std::array<uint8_t, kNumSym> vec{};
                for (int s = 0; s < kNumSym; s++) {
                    const uint8_t ps =
                        symmetry_change[size_t(c2)*kNumSym*kNumSym + u*kNumSym + s];
                    vec[s] = uint8_t((ps & 7)
                             | (sym_mul[uint8_t(ps >> 3)][sym_inv[u]] << 3));
                }
                return vec;
            };
            struct ChangeKey {
                uint8_t u;
                std::array<uint8_t, kNumSym> vec;
                bool operator<(const ChangeKey& o) const {
                    return u != o.u ? u < o.u : vec < o.vec;
                }
            };
            // pass 1 (parallel): the distinct changes with their first
            // occurrence in the sequential (id, rot) scan order - the id
            // assignment below must reproduce that discovery order exactly
            std::map<ChangeKey, uint64_t> first_occ;
            std::mutex first_occ_mtx;
            ParallelFor(num_slots, 4096, [&](uint64_t lo, uint64_t hi) {
                std::map<ChangeKey, uint64_t> local;
                for (uint64_t id = lo; id < hi; id++) {
                    const uint16_t rep = class_rep[slot_class_of[id]];
                    const uint16_t o = slot_orient_of[id];
                    for (int rot = 0; rot < kNumRot; rot++) {
                        const uint16_t np = raw_pos_change[rep][rot];
                        const uint16_t no = raw_orient_change[o][rot];
                        const uint32_t idx = uint32_t(np)*kNumOrient + no;
                        if (!((legal_bits[idx >> 6] >> (idx & 63)) & 1)) {
                            continue;
                        }
                        const uint64_t occ = id*kNumRot + uint64_t(rot);
                        const ChangeKey key{lehmer_to_sym[np],
                                            ChangeVec(lehmer_to_class[np],
                                                      lehmer_to_sym[np])};
                        auto [it, inserted] = local.try_emplace(key, occ);
                        if (!inserted && it->second > occ) {
                            it->second = occ;
                        }
                    }
                }
                std::scoped_lock lock(first_occ_mtx);
                for (const auto& [key, occ] : local) {
                    auto [it, inserted] = first_occ.try_emplace(key, occ);
                    if (!inserted && it->second > occ) {
                        it->second = occ;
                    }
                }
            });
            std::vector<std::pair<ChangeKey, uint64_t>> ordered(first_occ.begin(),
                                                                first_occ.end());
            std::sort(ordered.begin(), ordered.end(),
                      [](const auto& a, const auto& b) { return a.second < b.second; });
            if (ordered.size() > kMaxSymChanges) {
                LOG_CRITICAL("too many corner symmetry changes");
            }
            std::map<ChangeKey, uint8_t> change_id;
            for (size_t k = 0; k < ordered.size(); k++) {
                change_id.emplace(ordered[k].first, uint8_t(k));
                for (int s = 0; s < kNumSym; s++) {
                    sym_change[size_t(k)*kNumSym + s] = ordered[k].first.vec[s];
                }
            }
            sym_change_cnt = uint8_t(ordered.size());
            // pass 2 (parallel): the tables
            ParallelFor(num_slots, 4096, [&](uint64_t lo, uint64_t hi) {
                for (uint64_t id = lo; id < hi; id++) {
                    const uint16_t c = slot_class_of[id];
                    const uint16_t rep = class_rep[c];
                    const uint16_t o = slot_orient_of[id];
                    for (int rot = 0; rot < kNumRot; rot++) {
                        const uint16_t np = raw_pos_change[rep][rot];
                        const uint16_t no = raw_orient_change[o][rot];
                        const uint32_t idx = uint32_t(np)*kNumOrient + no;
                        if (!((legal_bits[idx >> 6] >> (idx & 63)) & 1)) {
                            slot_move[id][rot] = kIllegalMove;
                            continue;
                        }
                        const uint16_t c2 = lehmer_to_class[np];
                        const uint8_t u = lehmer_to_sym[np];
                        const uint32_t next =
                            slot_id[uint32_t(c2)*kNumOrient + FrameChange(no, u, pos_to_chi[np])];
                        if (next == kIllegalMove) {
                            LOG_CRITICAL("canonical corner successor slot not marked");
                        }
                        slot_move[id][rot] =
                            next | (uint32_t(change_id.at(ChangeKey{u, ChangeVec(c2, u)})) << 22);
                    }
                    for (int h = 0; h < kNumSym; h++) {
                        const bool in_stab = std::find(class_stab[c].begin(), class_stab[c].end(),
                                                       uint8_t(h)) != class_stab[c].end();
                        slot_image[id][h] = in_stab
                            ? slot_id[uint32_t(c)*kNumOrient + FrameChange(o, uint8_t(h), class_chi[c])]
                            : kIllegalMove;
                    }
                }
            });
            StageTime("slot tables");
            // the tiny tables in their flat upload layout (conj_rot has to
            // be ready here: the word computation below runs the final
            // Rotate, which reads it)
            conj_rot.assign(size_t(kNumSym)*kNumRot, 0);
            for (int s = 0; s < kNumSym; s++) {
                for (int rot = 0; rot < kNumRot; rot++) {
                    conj_rot[size_t(s)*kNumRot + rot] = conj_rot_arr[s][rot];
                }
            }
            // the word: value + move codes, via the exact final Rotate
            word.assign(size_t(num_slots)*kNumSym, ~uint64_t(0));
            ParallelFor(valid_pairs.size(), 4096, [&](uint64_t lo, uint64_t hi) {
                for (uint64_t k = lo; k < hi; k++) {
                    const uint32_t pair = valid_pairs[k];
                    const uint32_t id = pair >> 3;
                    const uint8_t sym = uint8_t(pair & 7);
                    uint64_t w = slot_value[id];
                    for (int rot = 0; rot < kNumRot; rot++) {
                        uint32_t n_slot = id;
                        uint8_t n_sym = sym;
                        uint8_t code = 3;
                        if (Rotate(n_slot, n_sym, uint8_t(rot))) {
                            code = slot_value[n_slot] < slot_value[id] ? 0
                                 : slot_value[n_slot] == slot_value[id] ? 1 : 2;
                        }
                        w |= uint64_t(code) << (8 + 2*rot);
                    }
                    word[size_t(id)*kNumSym + sym] = w;
                }
            });
        }

        StageTime("word");
        // ---- stage 7: the witness-conjugated rep encodings ----
        // conj_state[slot*6 + sym] = the encoding of the raw state
        // sym^-1 . R_slot . sym - the state the joint BFS's orbit identity
        // addresses at (slot, sym). Live combos must be fixed points (the
        // witness convention), phantom combos get their reachable escape.
        {
            const uint32_t num_slots = uint32_t(slot_value.size());
            std::vector<std::pair<uint16_t, uint16_t>> rep(size_t(num_slots),
                                                           {0xFFFF, 0xFFFF});
            ParallelFor(kNumPos, 256, [&](uint64_t lo, uint64_t hi) {
                for (uint64_t pos = lo; pos < hi; pos++) {
                    for (uint16_t orient = 0; orient < kNumOrient; orient++) {
                        const uint32_t v = raw_to_state[size_t(pos)*kNumOrient + orient];
                        if (v != kIllegalMove && (v & 7) == 0) {
                            rep[v >> 3] = {uint16_t(pos), orient};
                        }
                    }
                }
            });
            conj_state.assign(size_t(num_slots)*kNumSym, kIllegalMove);
            ParallelFor(num_slots, 2048, [&](uint64_t lo, uint64_t hi) {
                for (uint64_t id = lo; id < hi; id++) {
                    const auto [pos, orient] = rep[id];
                    if (pos == 0xFFFF) {
                        LOG_CRITICAL("corner conj_state: slot without a witness-0 state", uint32_t(id));
                    }
                    for (int sym = 0; sym < kNumSym; sym++) {
                        const uint8_t inv = sym_inv[sym];
                        const uint16_t cpos = piece_geometry::PosPermToLehmerPos(
                            ConjugatePosition(DecodePerm8(pos), inv));
                        const uint16_t corient = FrameChange(orient, inv, pos_to_chi[pos]);
                        conj_state[size_t(id)*kNumSym + sym] =
                            raw_to_state[size_t(cpos)*kNumOrient + corient];
                    }
                }
            });
            uint64_t bad = 0;
            for (uint32_t v : raw_to_state) {
                if (v != kIllegalMove && conj_state[(v >> 3)*kNumSym + (v & 7)] != v) {
                    bad++;
                }
            }
            for (uint32_t v : conj_state) {
                if (v == kIllegalMove) {
                    bad++;
                }
            }
            if (bad != 0) {
                LOG_CRITICAL("corner conj_state validation", uint64_t(bad), "mismatches");
            }
        }
        StageTime("conj state");
    }
};

}  // namespace


namespace {
// the compact in-memory form of raw_to_state: the sorted reachable
// (pos*2187 + orient) indices and their (slot << 3) | sym values (91 MB
// instead of 352 MB - the wasm heap is too tight for the flat table)
std::vector<uint32_t> compact_idx;
std::vector<uint32_t> compact_val;

void CompactRawToState() {
    compact_idx.clear();
    compact_val.clear();
    compact_idx.reserve(kExpectedReachable);
    compact_val.reserve(kExpectedReachable);
    const size_t size = size_t(kNumPos)*kNumOrient;
    for (size_t i = 0; i < size; i++) {
        const uint32_t v = raw_to_state[i];
        if (v != kIllegalMove) {
            compact_idx.push_back(uint32_t(i));
            compact_val.push_back(v);
        }
    }
    raw_to_state.clear();
    raw_to_state.shrink_to_fit();
}
}  // namespace


uint32_t RawToState(uint16_t pos, uint16_t orient) {
    if (compact_idx.empty()) {
        if (raw_to_state.empty()) {
            if (no_file_io) {
                LOG_CRITICAL("Corner Raw State table was not generated");
            }
            const std::string path = GetFilePath("corner_raw_to_state.bin");
            std::FILE* read_file = std::fopen(path.c_str(), "rb");
            if (!read_file) {
                LOG_CRITICAL("cannot open", path, "- delete the precomputation files to regenerate them");
            }
            raw_to_state.resize(size_t(kNumPos)*kNumOrient);
            if (std::fread(raw_to_state.data(), sizeof(uint32_t), raw_to_state.size(), read_file) != raw_to_state.size()) {
                LOG_CRITICAL("was not able to read file", path);
            }
            std::fclose(read_file);
        }
        CompactRawToState();
    }
    const uint32_t idx = uint32_t(pos)*kNumOrient + orient;
    const auto it = std::lower_bound(compact_idx.begin(), compact_idx.end(), idx);
    if (it == compact_idx.end() || *it != idx) {
        return kIllegalMove;
    }
    return compact_val[size_t(it - compact_idx.begin())];
}


void Init() {
    piece_geometry::CornerPositionData data = piece_geometry::BuildCornerPositionData();
    sym_change.assign(size_t(kMaxSymChanges)*kNumSym, 0);
    LoadMultipleOrGenerate("[1/3] Corner Module",
        [&](){
            ModuleBuild build;
            build.Run(data);
            // the raw state table has its own file: only the user input
            // conversion reads it, so it is loaded lazily at runtime
            if (!no_file_io) {
                const std::string path = GetFilePath("corner_raw_to_state.bin");
                if (std::FILE* write_file = std::fopen(path.c_str(), "wb")) {
                    if (std::fwrite(raw_to_state.data(), sizeof(uint32_t), raw_to_state.size(), write_file) != raw_to_state.size()) {
                        LOG_ERROR("failed to write full file for corner_raw_to_state.bin");
                    }
                    std::fclose(write_file);
                }
                else {
                    LOG_ERROR("not able to save corner_raw_to_state.bin");
                }
                raw_to_state.clear();
                raw_to_state.shrink_to_fit();
            }
            else {
                // keep only the compact form in memory
                CompactRawToState();
            }
            // the witness-conjugated rep table has its own file too; it is
            // kept in memory - the joint module's generation reads it and
            // frees it (lazy-loaded by corner::EnsureConjState otherwise)
            if (!no_file_io) {
                const std::string path = GetFilePath("corner_conj_state.bin");
                if (std::FILE* write_file = std::fopen(path.c_str(), "wb")) {
                    if (std::fwrite(conj_state.data(), sizeof(uint32_t), conj_state.size(), write_file) != conj_state.size()) {
                        LOG_ERROR("failed to write full file for corner_conj_state.bin");
                    }
                    std::fclose(write_file);
                }
                else {
                    LOG_ERROR("not able to save corner_conj_state.bin");
                }
            }
        },
        "corner_slot_move.bin", slot_move, size_t(kNumSlots),
        "corner_slot_image.bin", slot_image, size_t(kNumSlots),
        "corner_word.bin", word, size_t(kNumSlots)*kNumSym,
        "corner_conj_rot.bin", conj_rot, size_t(kNumSym)*kNumRot,
        "corner_sym_change.bin", sym_change, size_t(kMaxSymChanges)*kNumSym);
    if ((word[0] & 0xFF) != 0) {
        LOG_CRITICAL("the solved corner state has a nonzero heuristic value");
    }
}
}
