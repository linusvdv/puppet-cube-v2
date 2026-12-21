#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "edge.hpp"
#include "logger.hpp"
#include "piece_geometry.hpp"
#include "rotation.hpp"
#include "utils.hpp"
#include "parallel_hashmap/phmap.h"


namespace edge {
constexpr uint32_t kNumPos = 9985968;
constexpr uint16_t kNumSymChange = 921; // this is unfortunatly more than 256 (which would fit in uint8_t and could therefore be packed in a uint32_t with the position)

using piece_geometry::InitXYZOrient;
using piece_geometry::LehmerPosToPosPerm;
using piece_geometry::PosPermToLehmerPos;
using piece_geometry::SymmetryPositionRotation;


// this is the data used for rotation
std::vector<std::array<uint8_t, kNumRot>> rotation_change;
std::vector<std::array<uint64_t, kNumRot>> position_change;
std::vector<std::array<uint16_t, kNumSym>> symmetry_change;
std::vector<std::array<std::array<uint16_t, kNumRot>, kNumSym>> orientation_change;

// sorted lehmer codes of the position class representatives (the class id is
// the index); used to convert user input positions into the internal
// representation
std::vector<uint32_t> rep_lehmer_pos;


// most important one!
// ===================
void Rotate(uint32_t& pos, uint8_t& sym, uint16_t& orient, uint8_t rot) {
    // change rotation relative to symmetry
    rot = rotation_change[sym][rot];
    // position lookup (pos + symmetry change)
    uint64_t packed = position_change[pos][rot];
    uint32_t sym_change = packed >> kPosShift;
    pos = packed & kPosMask;
    // change symmetry
    uint16_t packed_sym = symmetry_change[sym_change][sym];
    uint8_t rel_sym = uint8_t(packed_sym>>8); // NOLINT
    sym = uint8_t(packed_sym);
    // orientation lookup
    orient = orientation_change[orient][rel_sym][rot]; // this rotation is not correct
}



void InitRotationChange(const std::array<Mat3i, kNumSym>& idx_to_mat_sym) {
    rotation_change = std::vector<std::array<uint8_t, kNumRot>>(kNumSym);
    for (uint8_t sym = 0; sym < kNumSym; sym++) {
        for (uint8_t rot = 0; rot < kNumRot; rot++) {
            RotRep rot_rep = idx_to_rot_rep[rot];
            Mat3i mat = MatMul(idx_to_mat_sym[sym],
                MatMul(rot_rep.matrix,
                MatTrans(idx_to_mat_sym[sym])));
            int activate = rot_rep.activate;
            for (int i = 0; i < 3; i++) {
                if (rot_rep.matrix[i][i] == 1) {
                    for (int j = 0; j < 3; j++) {
                        if (idx_to_mat_sym[sym][j][i] != 0) {
                            activate *= idx_to_mat_sym[sym][j][i];
                        }
                    }
                }
            }
            rotation_change[sym][rot] = mat_to_rot_rep[{mat, activate}].index;
        }
    }
}


// (class id, first writer symmetry) of a position permutation, computed
// from the orbit instead of a dense 12! lehmer lookup table (1.9 GB): the
// orbit minimum is the class representative, its index in the sorted
// rep_lehmer_pos is the class id; the symmetry is the first one mapping
// the representative to the permutation (the first writer convention the
// dense lookup used)
uint32_t LehmerPermToPacked(const std::array<std::array<uint8_t, kNumEdges>, kNumSym>& idx_piece_sym,
                            const std::array<uint8_t, kNumSym>& sym_trans,
                            const std::array<uint8_t, kNumEdges>& pos_perm) {
    std::array<uint8_t, kNumEdges> rep = pos_perm;
    for (uint32_t sym = 0; sym < kNumSym; sym++) {
        std::array<uint8_t, kNumEdges> image = SymmetryPositionRotation(idx_piece_sym, pos_perm, sym_trans[sym]);
        if (image < rep) {
            rep = image;
        }
    }
    const uint32_t rep_lehmer = PosPermToLehmerPos(rep);
    const auto it = std::lower_bound(rep_lehmer_pos.begin(), rep_lehmer_pos.end(), rep_lehmer);
    if (it == rep_lehmer_pos.end() || *it != rep_lehmer) {
        LOG_CRITICAL("Orbit minimum is not a class representative!");
    }
    const uint32_t class_id = uint32_t(it - rep_lehmer_pos.begin());
    for (uint32_t sym = 0; sym < kNumSym; sym++) {
        if (SymmetryPositionRotation(idx_piece_sym, rep, sym_trans[sym]) == pos_perm) {
            return class_id | (sym << kPosShift);
        }
    }
    LOG_CRITICAL("Permutation is not in the orbit of its representative!");
    return 0;
}


void InitPositionChangeSymmetryChange(const std::array<std::array<uint8_t, kNumEdges>, kNumRot>& idx_piece_rot,
                                      const std::array<std::array<uint8_t, kNumEdges>, kNumSym>& idx_piece_sym,
                                      const std::array<std::array<uint8_t, kNumSym>, kNumSym>& sym_mul_sym,
                                      const std::array<uint8_t, kNumSym>& sym_trans) {
    // find the position class representatives: the lexicographically smallest
    // permutation of every symmetry orbit; the 12! permutations are enumerated
    // in parallel over the 12*11 prefixes of the first two elements (the chunk
    // order over the prefixes is the lexicographic order)
    constexpr uint32_t kNumChunks = kNumEdges*(kNumEdges-1);
    std::vector<std::vector<std::array<uint8_t, kNumEdges>>> rep_perms(kNumChunks);
    {
        auto is_rep = [&](const std::array<uint8_t, kNumEdges>& pos_perm) {
            for (uint8_t sym = 0; sym < kNumSym; sym++) {
                if (SymmetryPositionRotation(idx_piece_sym, pos_perm, sym_trans[sym]) < pos_perm) {
                    return false;
                }
            }
            return true;
        };
        std::atomic<uint32_t> next_chunk(0);
        std::vector<std::jthread> threads;
        threads.reserve(Settings::GetNumThreads());
        for (int thread = 0; thread < Settings::GetNumThreads(); thread++) {
            threads.emplace_back([&](){
                uint32_t chunk;
                while ((chunk = next_chunk.fetch_add(1, std::memory_order_relaxed)) < kNumChunks) {
                    std::array<uint8_t, kNumEdges> pos_perm{};
                    pos_perm[0] = uint8_t(chunk/(kNumEdges-1)); // NOLINT
                    pos_perm[1] = uint8_t(chunk%(kNumEdges-1)); // NOLINT
                    if (pos_perm[1] >= pos_perm[0]) {
                        pos_perm[1]++;
                    }
                    uint8_t cnt = 2;
                    for (uint8_t i = 0; i < kNumEdges; i++) {
                        if (i != pos_perm[0] && i != pos_perm[1]) {
                            pos_perm[cnt++] = i;
                        }
                    }
                    do {
                        if (is_rep(pos_perm)) {
                            rep_perms[chunk].push_back(pos_perm);
                        }
                    } while (std::next_permutation(pos_perm.begin()+2, pos_perm.end()));
                }
            });
        }
    }

    // the position ids are the prefix sums of the representative counts over
    // the chunks (the chunk order is the lexicographic order)
    std::vector<uint32_t> rep_offset(kNumChunks+1, 0);
    for (uint32_t chunk = 0; chunk < kNumChunks; chunk++) {
        rep_offset[chunk+1] = rep_offset[chunk] + uint32_t(rep_perms[chunk].size());
    }
    if (rep_offset[kNumChunks] != kNumPos) {
        LOG_CRITICAL("Lehmer pos count not correct!");
    }

    // fill the representative lehmer codes and the active symmetry of every
    // representative; work stealing over representative ranges because the
    // representatives are heavily skewed towards the small chunk prefixes
    rep_lehmer_pos.assign(kNumPos, 0);
    std::unique_ptr<std::array<uint8_t, kNumSym>[]> rep_active_sym(new std::array<uint8_t, kNumSym>[kNumPos]);
    {
        constexpr uint64_t kRangeSize = 32768;
        const uint64_t num_ranges = (uint64_t(kNumPos)+kRangeSize-1)/kRangeSize;
        std::atomic<uint64_t> next_range(0);
        std::vector<std::jthread> threads;
        threads.reserve(Settings::GetNumThreads());
        for (int thread = 0; thread < Settings::GetNumThreads(); thread++) {
            threads.emplace_back([&](){
                uint64_t range;
                while ((range = next_range.fetch_add(1, std::memory_order_relaxed)) < num_ranges) {
                    uint64_t cnt = range*kRangeSize;
                    const uint64_t cnt_end = std::min(cnt+kRangeSize, uint64_t(kNumPos));
                    uint32_t chunk = 0;
                    while (rep_offset[chunk+1] <= cnt) {
                        chunk++;
                    }
                    while (cnt < cnt_end) {
                        const uint64_t chunk_end = std::min(cnt_end, uint64_t(rep_offset[chunk+1]));
                        for (; cnt < chunk_end; cnt++) {
                            const std::array<uint8_t, kNumEdges>& pos_perm = rep_perms[chunk][cnt - rep_offset[chunk]];
                            std::array<uint8_t, kNumSym> cur_active_sym;
                            std::array<uint32_t, kNumSym> cur_lehmer_pos{};
                            std::array<uint8_t, kNumSym> cur_lehmer_active{};
                            uint8_t cur_cnt = 0;
                            for (uint32_t sym = 0; sym < kNumSym; sym++) {
                                uint32_t lehmer_pos = PosPermToLehmerPos(SymmetryPositionRotation(idx_piece_sym, pos_perm, sym_trans[sym]));
                                bool found = false;
                                for (uint8_t i = 0; i < cur_cnt; i++) {
                                    if (cur_lehmer_pos[i] == lehmer_pos) {
                                        cur_active_sym[sym] = cur_lehmer_active[i];
                                        found = true;
                                        break;
                                    }
                                }
                                if (found) {
                                    // the image is already claimed by an
                                    // earlier symmetry of this representative
                                    continue;
                                }
                                cur_lehmer_pos[cur_cnt] = lehmer_pos;
                                cur_lehmer_active[cur_cnt] = uint8_t(sym); // NOLINT
                                cur_cnt++;
                                cur_active_sym[sym] = uint8_t(sym); // NOLINT
                            }
                            rep_lehmer_pos[cnt] = PosPermToLehmerPos(pos_perm);
                            rep_active_sym[cnt] = cur_active_sym;
                        }
                        chunk++;
                    }
                }
            });
        }
    }

    // deduplicate the active symmetry vectors in representative order
    std::vector<uint8_t> sym_pos_active_sym(kNumPos);
    std::map<std::array<uint8_t, kNumSym>, uint8_t> active_sym_map;
    std::vector<std::array<uint8_t, kNumSym>> sym_to_active_sym;
    for (uint32_t pos = 0; pos < kNumPos; pos++) {
        if (!active_sym_map.contains(rep_active_sym[pos])) {
            active_sym_map[rep_active_sym[pos]] = uint8_t(sym_to_active_sym.size()); // NOLINT
            sym_to_active_sym.push_back(rep_active_sym[pos]);
        }
        sym_pos_active_sym[pos] = active_sym_map[rep_active_sym[pos]];
    }
    if (sym_to_active_sym.size() > 256) {
        LOG_CRITICAL("Active symmetry count not correct!");
    }
    rep_active_sym.reset();
    std::vector<std::vector<std::array<uint8_t, kNumEdges>>>().swap(rep_perms);

    // precompute the next position and the symmetry change pair of every
    // (pos, rot) in parallel over position blocks; the symmetry change pair
    // (symmetry change id, active symmetry) fully determines the symmetry
    // change vector and is deduplicated locally per block. Only the symmetry
    // bits of the packed lookups are buffered for the final pass - the
    // position bits go into position_change right away - so there are no
    // global (pos, rot) helper arrays (~1.3 GB less peak memory, the tables
    // are bit identical)
    symmetry_change.assign(kNumSymChange, {});
    position_change.assign(kNumPos, {});
    LOG_MEMORY();
    constexpr uint32_t kChangeBlockSize = 65536;
    const uint32_t num_change_blocks = (kNumPos+kChangeBlockSize-1)/kChangeBlockSize;
    // fully written by the block pass below (no initialization needed)
    std::unique_ptr<uint8_t[]> packed_sym(new uint8_t[uint64_t(kNumPos)*kNumRot]);
    std::vector<std::vector<uint32_t>> block_pairs(num_change_blocks);
    {
        std::atomic<uint32_t> next_block(0);
        std::vector<std::jthread> threads;
        threads.reserve(Settings::GetNumThreads());
        for (int thread = 0; thread < Settings::GetNumThreads(); thread++) {
            threads.emplace_back([&](){
                uint32_t block;
                while ((block = next_block.fetch_add(1, std::memory_order_relaxed)) < num_change_blocks) {
                    std::unordered_set<uint32_t> seen_pairs;
                    for (uint32_t pos = block*kChangeBlockSize; pos < (block+1)*kChangeBlockSize && pos < kNumPos; pos++) {
                        const std::array<uint8_t, kNumEdges> pos_perm = LehmerPosToPosPerm(rep_lehmer_pos[pos]);
                        for (uint8_t rot = 0; rot < kNumRot; rot++) {
                            std::array<uint8_t, kNumEdges> image_perm = pos_perm;
                            for (uint8_t& edge_piece : image_perm) {
                                edge_piece = idx_piece_rot[rot][edge_piece];
                            }
                            uint32_t packed = LehmerPermToPacked(idx_piece_sym, sym_trans, image_perm);
                            const uint64_t idx = uint64_t(pos)*kNumRot+rot;
                            position_change[pos][rot] = packed & kPosMask;
                            packed_sym[idx] = uint8_t(packed >> kPosShift); // NOLINT
                            uint32_t pair = ((packed >> kPosShift) << 8) | sym_pos_active_sym[packed & kPosMask];
                            if (seen_pairs.insert(pair).second) {
                                block_pairs[block].push_back(pair);
                            }
                        }
                    }
                }
            });
        }
    }

    // merge the blocks in order: the first occurrence of every symmetry
    // change vector over the (pos, rot) order defines its id; the pair value
    // maps directly to the id (the final pass recomputes the pair of every
    // (pos, rot) from the buffered symmetry bits)
    int sym_change_cnt = 0;
    std::map<std::array<uint16_t, kNumSym>, int> sym_change_map;
    std::vector<std::unordered_map<uint32_t, uint32_t>> block_pair_global(num_change_blocks);
    for (uint32_t block = 0; block < num_change_blocks; block++) {
        for (uint32_t pair : block_pairs[block]) {
            uint32_t next_sym_change = pair >> 8;
            uint32_t next_pos_active_sym = pair & 0xFF;
            std::array<uint16_t, kNumSym> cur_sym_change;
            cur_sym_change.fill(uint16_t(-1));
            for (int sym = 0; sym < kNumSym; sym++) {
                cur_sym_change[sym] = sym_to_active_sym[next_pos_active_sym][sym_mul_sym[next_sym_change][sym]];
            }
            if (!sym_change_map.contains(cur_sym_change)) {
                symmetry_change[sym_change_cnt] = cur_sym_change;
                sym_change_map[cur_sym_change] = sym_change_cnt;
                sym_change_cnt++;
            }
            block_pair_global[block][pair] = uint32_t(sym_change_map[cur_sym_change]);
        }
    }

    // the symmetry_change shall also include the relative symmetry change and not only the absolute
    for (std::array<uint16_t, kNumSym>& cur_sym_change : symmetry_change) {
        for (int sym = 0; sym < kNumSym; sym++) {
            // C = B * A^-1 = B * A^T
            uint16_t relative_sym = sym_mul_sym[cur_sym_change[sym]][sym_trans[sym]];
            cur_sym_change[sym] |= relative_sym << 8;
        }
    }

    if (sym_change_cnt != kNumSymChange) {
        LOG_CRITICAL("Wrong precomputation with symmetry change");
    }

    // write the symmetry change ids into the high bits of the position
    // change table (the low bits - the next position - are already there)
    {
        std::atomic<uint32_t> next_block(0);
        std::vector<std::jthread> threads;
        threads.reserve(Settings::GetNumThreads());
        for (int thread = 0; thread < Settings::GetNumThreads(); thread++) {
            threads.emplace_back([&](){
                uint32_t block;
                while ((block = next_block.fetch_add(1, std::memory_order_relaxed)) < num_change_blocks) {
                    const std::unordered_map<uint32_t, uint32_t>& pair_global = block_pair_global[block];
                    for (uint32_t pos = block*kChangeBlockSize; pos < (block+1)*kChangeBlockSize && pos < kNumPos; pos++) {
                        for (uint8_t rot = 0; rot < kNumRot; rot++) {
                            const uint64_t idx = uint64_t(pos)*kNumRot+rot;
                            uint32_t pair = (uint32_t(packed_sym[idx]) << 8)
                                            | sym_pos_active_sym[uint32_t(position_change[pos][rot]) & kPosMask];
                            position_change[pos][rot] |= uint64_t(pair_global.at(pair)) << kPosShift;
                        }
                    }
                }
            });
        }
    }
}


// this is computed multiple times but as it is so fast this is fine
void InitDefaultToSymOrient(std::array<std::array<uint16_t, kNumOrient>, kNumSym>& default_to_sym_orient,
                            const std::array<Vec3i, kNumEdges>& idx_to_xyz_pos,
                            const std::array<Mat3i, kNumSym>& idx_to_mat_sym,
                            const std::array<std::array<uint8_t, kNumEdges>, kNumSym>& idx_piece_sym) {
    std::array<std::map<Vec3i, uint16_t>, kNumEdges> xyz_to_idx_orient;
    std::array<std::array<Vec3i, 2>, kNumEdges> idx_to_xyz_orient;
    InitXYZOrient(idx_to_xyz_pos, idx_to_xyz_orient, xyz_to_idx_orient);
    std::array<uint16_t, kNumSym> default_orient_change;
    for (uint16_t i = 0; i < kNumOrient; i++) {
        uint16_t orientation = i | (uint16_t(std::popcount(i)%2 == 1) << (kNumEdges-1)); // this is flipping the last bit to the correct place
        for (int sym = 0; sym < kNumSym; sym++) {
            uint16_t next_orientation = 0;
            for (int j = 0; j < kNumEdges; j++) {
                Vec3i edge_orient = idx_to_xyz_orient[j][(orientation>>j)&1];
                uint16_t next_pos = idx_piece_sym[sym][j];
                Vec3i next_edge_orient = MatVecMul(idx_to_mat_sym[sym], edge_orient);;
                next_orientation |= xyz_to_idx_orient[next_pos][next_edge_orient] << next_pos;
            }
            if (i == 0) {
                default_orient_change[sym] = next_orientation;
            }
            next_orientation ^= default_orient_change[sym];
            next_orientation &= kNumOrient-1;
            default_to_sym_orient[sym][i] = next_orientation;
        }
    }
}


void InitOrientationChange(const std::array<Vec3i, kNumEdges>& idx_to_xyz_pos,
                           const std::array<Mat3i, kNumSym>& idx_to_mat_sym,
                           const std::array<std::array<uint8_t, kNumEdges>, kNumRot>& idx_piece_rot,
                           const std::array<std::array<uint8_t, kNumEdges>, kNumSym>& idx_piece_sym) {
    std::array<std::map<Vec3i, uint16_t>, kNumEdges> xyz_to_idx_orient;
    std::array<std::array<Vec3i, 2>, kNumEdges> idx_to_xyz_orient;
    InitXYZOrient(idx_to_xyz_pos, idx_to_xyz_orient, xyz_to_idx_orient);

    std::array<std::array<uint16_t, kNumRot>, kNumOrient> orient_rot;
    for (uint16_t i = 0; i < kNumOrient; i++) {
        uint16_t orient = i | (uint16_t(std::popcount(i)%2 == 1) << (kNumEdges-1)); // this is flipping the last bit to the correct place
        for (uint8_t rot = 0; rot < kNumRot; rot++) {
            uint16_t next_orient = 0;
            for (uint8_t j = 0; j < kNumEdges; j++) {
                Vec3i edge_orient = idx_to_xyz_orient[j][(orient>>j)&1];
                Vec3i next_edge_orient = edge_orient;
                uint8_t next_pos = idx_piece_rot[rot][j];
                if (next_pos != j) { // changing this piece with the rotation
                    next_edge_orient = MatVecMul(idx_to_rot_rep[rot].matrix, edge_orient);
                }
                next_orient |= xyz_to_idx_orient[next_pos][next_edge_orient] << next_pos;
            }
            orient_rot[i][rot] = next_orient & (kNumOrient-1);
        }
    }

    std::array<std::array<uint16_t, kNumOrient>, kNumSym> default_to_sym_orient;
    InitDefaultToSymOrient(default_to_sym_orient, idx_to_xyz_pos, idx_to_mat_sym, idx_piece_sym);

    orientation_change.assign(kNumOrient, {});
    for (uint16_t orientation = 0; orientation < kNumOrient; orientation++) {
        for (uint8_t rel_sym = 0; rel_sym < kNumSym; rel_sym++) {
            for (uint8_t rot = 0; rot < kNumRot; rot++) {
                uint16_t next_orient = orient_rot[orientation][rot];
                uint16_t next_orient_sym = default_to_sym_orient[rel_sym][next_orient];
                orientation_change[orientation][rel_sym][rot] = next_orient_sym;
            }
        }
    }
}




void Init() {
    // shared position, symmetry and orientation construction
    piece_geometry::EdgeSymmetryData data = piece_geometry::BuildEdgeSymmetryData();

    LoadOrGenerate("[1/7] Edge Rotation Change", [&](){InitRotationChange(data.idx_to_mat_sym);},
                   "edge_rotation_change.bin", rotation_change, kNumSym);
    LoadMultipleOrGenerate("[2/7] Edge Position Change, Symmetry Change, Representative Positions", [&](){InitPositionChangeSymmetryChange(data.idx_piece_rot, data.idx_piece_sym, data.sym_mul_sym, data.sym_trans);},
                           "edge_position_change.bin", position_change, kNumPos,
                           "edge_symmetry_change.bin", symmetry_change, kNumSymChange,
                           "edge_rep_lehmer.bin", rep_lehmer_pos, kNumPos);
    LoadOrGenerate("[3/7] Edge Orientation Change", [&](){InitOrientationChange(data.idx_to_xyz_pos, data.idx_to_mat_sym, data.idx_piece_rot, data.idx_piece_sym);},
                   "edge_orientation_change.bin", orientation_change, kNumOrient);
}
}
