#include "walk.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#include <cuda_runtime.h>

#include "logger.hpp"

namespace edgecov {

namespace {

// ==================== device side ====================
// the tiny tables live IN SHARED MEMORY (copied from the constant-bank
// uploads at block start): divergent constant-cache reads replay once per
// unique address in a warp - the em updates alone (12 divergent byte loads
// per move) dominated that serialization - while shared memory only pays
// bank conflicts. The big tables are raw device pointers passed through
// the kernel params (which sit in the constant bank as well).

__constant__ uint8_t c_em[kNumRot * 24];       // [rot][2*slot + marker]
__constant__ uint8_t c_conj_rot[6 * kNumRot];  // [sym][std rot]
__constant__ uint8_t c_sym_change[32 * 6];     // [change][sym]

constexpr int kEmBytes = kNumRot * 24;
constexpr int kConjBytes = 6 * kNumRot;
constexpr int kSymBytes = 32 * 6;

struct DeviceCounters {
    // unsigned long long (not uint64_t): the device atomics only overload
    // unsigned long long on lp64 hosts
    unsigned long long hits;
    unsigned long long distinct;
    unsigned long long bad_end;
    unsigned long long bad_parity;
    unsigned long long bad_row;
    unsigned long long early_marks;  // in-region marks from mid-walk X visits
    unsigned long long region[8];
};

struct KernelParams {
    uint64_t seed;
    uint64_t k0;
    uint64_t k1;
    uint32_t x_slot;
    uint32_t x_sym;
    uint32_t x_new;       // X's id in the renumbered (usable) combo space
    uint32_t solved_new;  // solved's id in the same space (the walk start)
    uint32_t num_new;     // the number of usable combos
    uint32_t early_marks; // 0/1: mark edge states when a walk passes X early
    uint32_t stride;        // elements per s level: c[s][combo] (naive mode)
    uint32_t s_max;
    uint32_t walk_len;
    uint32_t dist_solved;
    uint32_t permute;       // 0/1
    uint32_t parity_x;
    uint64_t region_bits;    // M: the bitmap covers idx' < M
    uint64_t region_eighth;  // kEdgeStates / 8
    uint32_t* slot_move;     // [slot * 18 + conj rot]
    uint32_t* slot_image;    // [slot * 6 + h]
    uint8_t* dist;           // [slot * 6 + sym]
    float* c;                // [s][combo] (naive mode)
    uint16_t* rows16;        // [(combo * (s_max+1) + s) * 18 + rot]
    float* rows32;           // the same layout
    uint8_t* fused;          // [new_combo * (s_max+1) + s] * 108 (fused mode)
    uint32_t* alias_rows;    // [new_combo * (s_max+1) + s] * 18 (alias mode);
                              // filtered: [... + s) * kNumLast + last] * 18
    uint32_t* trans;         // [new_combo * 18 + rot] (alias/fused modes)
    uint32_t filter_dup;     // 0/1: the alias rows are last-move tracked
                              // (rows16_f); the kernel carries `last`
    uint16_t* rows16_f;      // the filtered cums (generation input only)
    uint32_t* new_of_old;    // [old combo] -> new id (generation only)
    uint32_t* old_of_new;    // [new combo] -> old id (generation only)
    unsigned long long* bitmap;
    DeviceCounters* counters;
};


// the shared-memory tiny tables (em / conj_rot / sym_change)
struct TinyTables {
    const uint8_t* em;
    const uint8_t* conj_rot;
    const uint8_t* sym_change;
};


// the device twin of corner::Rotate: 3 lookups (conj_rot -> slot_move ->
// sym_change; slot_image only for stabilizer successors, ~3%)
__device__ inline bool DRotate(const KernelParams& p, const TinyTables& tt,
                               uint32_t& slot, uint8_t& sym, uint8_t rot) {
    rot = tt.conj_rot[size_t(sym) * kNumRot + rot];
    const uint32_t packed = p.slot_move[size_t(slot) * kNumRot + rot];
    if (packed == corner::kIllegalMove) {
        return false;
    }
    const uint32_t next = packed & corner::kSlotIdMask;
    const uint8_t sh =
        tt.sym_change[size_t((packed >> 22) & 31) * corner::kNumSym + sym];
    sym = uint8_t(sh & 7);
    const uint8_t h = uint8_t(sh >> 3);
    slot = h != 0 ? p.slot_image[size_t(next) * corner::kNumSym + h] : next;
    return true;
}


// ==================== the fused row format ====================
// per (combo, s): 18 rotations as 9 aligned 12-byte pairs
//   [transA u32 @ +0][cumA u16 @ +4][cumB u16 @ +6][transB u32 @ +8]
// cum = the rows16 cumulative weight of that (std) rotation, trans =
// {combo' << 8 | dist' << 1 | legal}. One row read therefore serves the
// sampling AND the successor AND the slack update - the whole move is a
// single dependent DRAM round trip (the trans load after the scan hits
// L1: its sector was fetched with the cums), instead of the
// row -> slot_move -> dist chain of the rows16 mode.

constexpr uint32_t kFusedRowBytes = 108;
constexpr uint32_t kFusedIllegal = 0;  // bit 0 clear = illegal successor

__device__ inline uint32_t FusedCombo(const uint32_t trans) {
    return trans >> 8;
}
__device__ inline uint32_t FusedDist(const uint32_t trans) {
    return (trans >> 1) & 63;
}


// encodes the current edge state e and marks its bit (the shared tail of
// the walk end and the early marks); read-first: the plain load skips the
// atomic for already-set bits (the common case late in a run)
__device__ inline void MarkEdges(const KernelParams& p, const uint8_t e[12],
                                 unsigned long long* sh_hits,
                                 unsigned long long* sh_region) {
    uint32_t parity = 0;
    const uint64_t idx = EncodeEdges(e, &parity);
    if (parity != p.parity_x) {
        atomicAdd(&p.counters->bad_parity, 1);
        return;
    }
    uint64_t ridx = idx;
    if (p.permute != 0) {
        ridx = (idx * kIndexPermuteMul) % kEdgeStates;
    }
    if (sh_region != nullptr) {
        atomicAdd(&sh_region[ridx / p.region_eighth], 1);
    }
    if (ridx < p.region_bits) {
        if (sh_hits != nullptr) {
            atomicAdd(sh_hits, 1);
        }
        const uint64_t w = ridx >> 6;
        const uint64_t bit = 1ULL << (ridx & 63);
        if ((p.bitmap[w] & bit) == 0) {
            const uint64_t old = atomicOr(&p.bitmap[w], bit);
            if (!(old & bit)) {
                atomicAdd(&p.counters->distinct, 1);
            }
        }
    }
}


// ==================== the walk state machine ====================
// one walk as a resumable object: Init(seed, walk_idx) -> Step() per move
// -> Finish() records it. Every walk is a pure function of (seed,
// walk_idx) - the interleaved kernels only change WHICH thread runs it,
// never the walk itself.
//
// State encoding: the rows/naive modes carry the ORIGINAL combo space
// (slot, sym); the alias/fused modes carry the RENUMBERED usable-combo id
// in `slot` (sym unused there) - their tables are built over the usable
// subset only (~1.2% of the space), which makes them L2 resident.

enum WalkOutcome : uint8_t {
    kAlive = 0,  // stepping
    kDead = 1,   // table inconsistency (bad_row): stop, count once
};

template <int Mode>
struct WalkState {
    WalkRng rng;
    uint32_t slot;
    uint8_t sym;
    uint32_t s;
    int dist_v;
    uint8_t last;  // the previous move (filter_dup alias mode only;
                   // kLastNone at the walk start)
    uint8_t e[kNumEdges];
    uint8_t outcome = kAlive;
    WalkRecord* rec = nullptr;

    __device__ void Init(const KernelParams& p, uint64_t walk_idx,
                         WalkRecord* record) {
        rng.Init(p.seed, walk_idx);
        if constexpr (Mode == kModeAlias || Mode == kModeFused) {
            slot = p.solved_new;  // the renumbered solved combo
            sym = 0;
        } else {
            slot = 0;  // the solved corner state
            sym = 0;
        }
        s = p.s_max;
        dist_v = int(p.dist_solved);
        last = uint8_t(kLastNone);
        rec = record;
#pragma unroll
        for (int i = 0; i < kNumEdges; i++) {
            e[i] = uint8_t(2 * i);  // solved: piece i at slot i, marker 0
        }
        outcome = kAlive;
    }

    // one move; returns the new outcome
    __device__ uint8_t Step(const KernelParams& p, const TinyTables& tt,
                            uint32_t step) {
        if (outcome != kAlive) {
            return outcome;
        }
        const uint64_t draw = rng.Next();

        // table inconsistency guard: with consistent tables s stays in
        // [0, s_max] (a move is only picked when its remaining slack is
        // valid) - a corrupted table would underflow s and the row index
        // below would read out of bounds, so degrade to a counted violation
        if (int(s) < 0 || int(s) > int(p.s_max)) {
            atomicAdd(&p.counters->bad_row, 1);
            outcome = kDead;
            return outcome;
        }

        uint8_t rot;
        if (Mode == kModeAlias) {
            // Walker alias sampling: no scan. One 4-byte entry
            // {threshold u16 | alias u8 | spare} per rotation; the column
            // comes from the draw's high bits, the accept test from its
            // low 16 bits. The successor of the drawn column issues IN
            // PARALLEL with the entry (both addresses are known before
            // the compare); only an alias fire needs a second, dependent
            // load. The entry's t==0 && a==255 marks a never-visited row.
            // filter_dup: the row is indexed by the previous move too -
            // the pre-masked conditional of the clean measure (the walk
            // can only step into rows whose F weight was positive, so a
            // zero row is never entered).
            const uint32_t c = uint32_t(draw >> 32) % 18;
            const uint32_t r = uint32_t(draw & 0xFFFF);
            const size_t row_base =
                size_t(slot) * (p.s_max + 1) + s;
            const uint32_t* row =
                p.filter_dup != 0
                    ? p.alias_rows + (row_base * kNumLast + last) * 18
                    : p.alias_rows + row_base * 18;
            const uint32_t trans_direct = p.trans[size_t(slot) * 18 + c];
            const uint32_t entry = row[c];
            const uint32_t t = entry & 0xFFFF;
            const uint32_t a = (entry >> 16) & 0xFF;
            const bool accept = r < t;
            rot = uint8_t(accept ? c : a);
            if (rot == 255) {
                atomicAdd(&p.counters->bad_row, 1);  // never-visited state
                outcome = kDead;
                return outcome;
            }
            const uint32_t trans =
                accept ? trans_direct : p.trans[size_t(slot) * 18 + rot];
            if ((trans & 1) == 0) {
                atomicAdd(&p.counters->bad_row, 1);  // illegal successor
                outcome = kDead;
                return outcome;
            }
            const uint32_t ncombo = FusedCombo(trans);
            const int dist_u = int(FusedDist(trans));
            s = int(s) - 1 - dist_u + dist_v;
            dist_v = dist_u;
            slot = ncombo;
            last = rot;
            if (rec != nullptr) {
                rec->moves[step] = rot;
            }
        } else if (Mode == kModeFused) {
            // the fused row: scan the 18 cums (all hoisted - one sector
            // fetch serves the row), then read the chosen trans from L1
            const uint8_t* row =
                p.fused + (size_t(slot) * (p.s_max + 1) + s) * kFusedRowBytes;
            uint16_t cum[18];
#pragma unroll
            for (int k = 0; k < 9; k++) {
                cum[2 * k] =
                    *reinterpret_cast<const uint16_t*>(row + 12 * k + 4);
                cum[2 * k + 1] =
                    *reinterpret_cast<const uint16_t*>(row + 12 * k + 6);
            }
            if (cum[17] == 0) {
                atomicAdd(&p.counters->bad_row, 1);  // never-visited state
                outcome = kDead;
                return outcome;
            }
            uint32_t r = uint32_t(draw >> 48);
            if (r > 65534) {
                r = 65534;  // 1/65536 of the mass shifts to move 17
            }
            int m = 17;
#pragma unroll
            for (int j = 0; j < 18; j++) {
                if (cum[j] > r) {
                    m = j;
                    break;
                }
            }
            rot = uint8_t(m);
            const uint32_t trans = *reinterpret_cast<const uint32_t*>(
                row + 12 * (m >> 1) + ((m & 1) ? 8 : 0));
            if ((trans & 1) == 0) {
                atomicAdd(&p.counters->bad_row, 1);  // illegal successor
                outcome = kDead;
                return outcome;
            }
            const uint32_t ncombo = FusedCombo(trans);
            const int dist_u = int(FusedDist(trans));
            s = int(s) - 1 - dist_u + dist_v;
            dist_v = dist_u;
            slot = ncombo;
            if (rec != nullptr) {
                rec->moves[step] = rot;
            }
        } else if (Mode == kModeRows16 || Mode == kModeRows32) {
            // sample the move from the cumulative row of (v, s): the entry
            // index IS the standard rotation, zero-weight (illegal or
            // overshooting) moves leave the row flat and are never picked
            const size_t combo = size_t(slot) * 6 + sym;
            const size_t base = (combo * (p.s_max + 1) + s) * 18;
            int m = 17;
            if (Mode == kModeRows16) {
                const uint16_t* row = p.rows16 + base;
                if (row[17] == 0) {
                    atomicAdd(&p.counters->bad_row, 1);  // never-visited state
                    outcome = kDead;
                    return outcome;
                }
                uint32_t r = uint32_t(draw >> 48);
                if (r > 65534) {
                    r = 65534;  // 1/65536 of the mass shifts to move 17
                }
#pragma unroll
                for (int j = 0; j < 18; j++) {
                    if (row[j] > r) {
                        m = j;
                        break;
                    }
                }
            } else {
                const float* row = p.rows32 + base;
                if (row[17] == 0.0f) {
                    atomicAdd(&p.counters->bad_row, 1);
                    outcome = kDead;
                    return outcome;
                }
                const float r =
                    float(draw >> 40) * (1.0f / 16777216.0f);  // [0, 1)
#pragma unroll
                for (int j = 0; j < 18; j++) {
                    if (row[j] > r) {
                        m = j;
                        break;
                    }
                }
            }
            rot = uint8_t(m);
            if (!ApplyTransition(p, tt, rot)) {
                return outcome;
            }
            if (rec != nullptr) {
                rec->moves[step] = rot;
            }
        } else {
            // naive: the doc's walk verbatim - the 18 weights C[u][t] from
            // the float table, then a draw over their sum
            float cum[18];
            float acc = 0;
            for (int r_i = 0; r_i < kNumRot; r_i++) {
                float w = 0;
                uint32_t uslot = slot;
                uint8_t usym = sym;
                if (DRotate(p, tt, uslot, usym, uint8_t(r_i))) {
                    const size_t u = size_t(uslot) * 6 + usym;
                    const int t = int(s) - 1 - int(p.dist[u]) + dist_v;
                    if (t >= 0 && t <= int(p.s_max)) {
                        w = p.c[size_t(t) * p.stride + u];
                    }
                }
                acc += w;
                cum[r_i] = acc;
            }
            if (acc <= 0) {
                atomicAdd(&p.counters->bad_row, 1);  // stuck: C[v][s] == 0
                outcome = kDead;
                return outcome;
            }
            const float r = float(draw >> 40) * (1.0f / 16777216.0f);
            const float target = r * acc;
            int m = 17;
#pragma unroll
            for (int j = 0; j < 18; j++) {
                if (cum[j] > target) {
                    m = j;
                    break;
                }
            }
            rot = uint8_t(m);
            if (!ApplyTransition(p, tt, rot)) {
                return outcome;
            }
            if (rec != nullptr) {
                rec->moves[step] = rot;
            }
        }

        // the edge updates: one em row of the chosen rotation
        const uint8_t* emr = tt.em + size_t(rot) * 24;
#pragma unroll
        for (int i = 0; i < kNumEdges; i++) {
            e[i] = emr[e[i]];
        }

        // an early pass through X (possible from move dist[X] on) already
        // witnesses the current edge state as solvable within the walk
        // length: mark it for free. Only the production modes, and only
        // before the final move (the final one is Finish's job).
        if constexpr (Mode == kModeAlias || Mode == kModeFused) {
            if (p.early_marks != 0 && slot == p.x_new &&
                step + 1 < p.walk_len) {
                atomicAdd(&p.counters->early_marks, 1);
                MarkEdges(p, e, nullptr, nullptr);
            }
        }
        return outcome;
    }

    // the rows16/32/naive successor chain (the fused mode folded it into
    // the row); returns false when the walk died
    __device__ bool ApplyTransition(const KernelParams& p, const TinyTables& tt,
                                    uint8_t rot) {
        uint32_t nslot = slot;
        uint8_t nsym = sym;
        if (!DRotate(p, tt, nslot, nsym, rot)) {
            atomicAdd(&p.counters->bad_row, 1);
            outcome = kDead;
            return false;
        }
        const size_t u = size_t(nslot) * 6 + nsym;
        const int dist_u = int(p.dist[u]);
        s = int(s) - 1 - dist_u + dist_v;
        dist_v = dist_u;
        slot = nslot;
        sym = nsym;
        return true;
    }

    // the walk end checks + the bitmap/record bookkeeping
    __device__ void Finish(const KernelParams& p, unsigned long long* sh_hits,
                           unsigned long long* sh_region) {
        if (outcome == kDead) {
            return;
        }
        if constexpr (Mode == kModeAlias || Mode == kModeFused) {
            if (slot != p.x_new || s != 0) {
                atomicAdd(&p.counters->bad_end, 1);
                return;
            }
        } else {
            if (slot != p.x_slot || sym != p.x_sym || s != 0) {
                atomicAdd(&p.counters->bad_end, 1);
                return;
            }
        }
        uint32_t parity = 0;
        const uint64_t idx = EncodeEdges(e, &parity);
        if (parity != p.parity_x) {
            atomicAdd(&p.counters->bad_parity, 1);
            return;
        }
        uint64_t ridx = idx;
        if (p.permute != 0) {
            ridx = (idx * kIndexPermuteMul) % kEdgeStates;
        }
        if (sh_region != nullptr) {
            atomicAdd(&sh_region[ridx / p.region_eighth], 1);
        }
        if (ridx < p.region_bits) {
            if (sh_hits != nullptr) {
                atomicAdd(sh_hits, 1);
            }
            const uint64_t w = ridx >> 6;
            const uint64_t bit = 1ULL << (ridx & 63);
            if ((p.bitmap[w] & bit) == 0) {
                const uint64_t old = atomicOr(&p.bitmap[w], bit);
                if (!(old & bit)) {
                    atomicAdd(&p.counters->distinct, 1);
                }
            }
        }
        if (rec != nullptr) {
#pragma unroll
            for (int i = 0; i < kNumEdges; i++) {
                rec->e[i] = e[i];
            }
            // the successful walk ends at X by construction; the renumbered
            // modes store the human-readable X rather than their internal id
            rec->slot = p.x_slot;
            rec->sym = p.x_sym;
            rec->s = uint8_t(s);
            rec->parity = uint8_t(parity);
            rec->reserved = 0;
            rec->reserved2 = 0;
            rec->idx = ridx;
        }
    }
};


// loads the tiny tables into shared memory (block start, once)
__device__ void LoadTinyTables(uint8_t* sh_em, uint8_t* sh_conj,
                               uint8_t* sh_sym, int tid, int blockDimX) {
    for (int i = tid; i < kEmBytes; i += blockDimX) {
        sh_em[i] = c_em[i];
    }
    for (int i = tid; i < kConjBytes; i += blockDimX) {
        sh_conj[i] = c_conj_rot[i];
    }
    for (int i = tid; i < kSymBytes; i += blockDimX) {
        sh_sym[i] = c_sym_change[i];
    }
}


// the interleaved sampling kernel: every thread runs IW walks of its
// grid-stride share SIMULTANEOUSLY, one move of each per step - the
// walks' dependent load chains overlap, which is the whole point (the
// kernel is memory-latency bound, not bandwidth bound). The walk index
// mapping stays a pure function per walk, so the results are bit
// identical to any other interleave factor or thread count.
template <int Mode, int IW>
__global__ void WalkKernel(KernelParams p) {
    __shared__ unsigned long long sh_hits;
    __shared__ unsigned long long sh_region[8];
    __shared__ uint8_t sh_em[kEmBytes];
    __shared__ uint8_t sh_conj[kConjBytes];
    __shared__ uint8_t sh_sym[kSymBytes];
    if (threadIdx.x == 0) {
        sh_hits = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            sh_region[i] = 0;
        }
    }
    LoadTinyTables(sh_em, sh_conj, sh_sym, int(threadIdx.x), int(blockDim.x));
    __syncthreads();
    const TinyTables tt{sh_em, sh_conj, sh_sym};

    const uint64_t count = p.k1 - p.k0;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (uint64_t g = tid; g < count; g += stride * IW) {
        WalkState<Mode> ws[IW];
#pragma unroll
        for (int w = 0; w < IW; w++) {
            const uint64_t wi = g + uint64_t(w) * stride;
            if (wi < count) {
                ws[w].Init(p, p.k0 + wi, nullptr);
            } else {
                ws[w].outcome = kDead;  // nothing to run in this lane
            }
        }
        for (uint32_t step = 0; step < p.walk_len; step++) {
#pragma unroll
            for (int w = 0; w < IW; w++) {
                ws[w].Step(p, tt, step);
            }
        }
#pragma unroll
        for (int w = 0; w < IW; w++) {
            ws[w].Finish(p, &sh_hits, sh_region);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(&p.counters->hits, sh_hits);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            atomicAdd(&p.counters->region[i], sh_region[i]);
        }
    }
}


// the dump kernel (validation artifact): one walk per index, records out
template <int Mode>
__global__ void DumpKernel(KernelParams p, WalkRecord* out) {
    __shared__ uint8_t sh_em[kEmBytes];
    __shared__ uint8_t sh_conj[kConjBytes];
    __shared__ uint8_t sh_sym[kSymBytes];
    LoadTinyTables(sh_em, sh_conj, sh_sym, int(threadIdx.x), int(blockDim.x));
    __syncthreads();
    const TinyTables tt{sh_em, sh_conj, sh_sym};
    const uint64_t count = p.k1 - p.k0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        WalkState<Mode> ws;
        ws.Init(p, p.k0 + i, &out[i]);
        for (uint32_t step = 0; step < p.walk_len; step++) {
            ws.Step(p, tt, step);
        }
        ws.Finish(p, nullptr, nullptr);
    }
}


// ==================== the fused table generation ====================
// one thread per USABLE combo (renumbered space): the 18 successor
// transitions (shared by all slack rows) and the (s_max+1) rows with the
// rows16 cums interleaved with the packed transitions. Pure repackaging:
// the walk kernel's fused mode produces bit-identical walks to rows16 by
// construction (the renumbering only relabels the row addresses).

__global__ void GenFusedKernel(KernelParams p) {
    __shared__ uint8_t sh_em[kEmBytes];
    __shared__ uint8_t sh_conj[kConjBytes];
    __shared__ uint8_t sh_sym[kSymBytes];
    LoadTinyTables(sh_em, sh_conj, sh_sym, int(threadIdx.x), int(blockDim.x));
    __syncthreads();
    const TinyTables tt{sh_em, sh_conj, sh_sym};

    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t nu = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         nu < p.num_new; nu += stride) {
        const uint32_t old = p.old_of_new[nu];
        const uint32_t slot = old / 6;
        const uint8_t sym = uint8_t(old % 6);

        uint32_t trans[18];
#pragma unroll
        for (int j = 0; j < 18; j++) {
            uint32_t nslot = slot;
            uint8_t nsym = sym;
            if (!DRotate(p, tt, nslot, nsym, uint8_t(j))) {
                trans[j] = kFusedIllegal;
                continue;
            }
            const uint32_t nold = nslot * 6 + nsym;
            const uint32_t nnew = p.new_of_old[nold];
            if (nnew == kNotUsable) {
                // never reachable mid-walk (the successor argument); kept
                // illegal so an accidental pick bails loudly
                trans[j] = kFusedIllegal;
                continue;
            }
            const uint32_t ndist = p.dist[nold];
            trans[j] = (nnew << 8) | (ndist << 1) | 1u;
        }

        for (uint32_t s = 0; s <= p.s_max; s++) {
            const size_t rbase = (size_t(old) * (p.s_max + 1) + s) * 18;
            uint8_t* row = p.fused + (nu * (p.s_max + 1) + s) * kFusedRowBytes;
#pragma unroll
            for (int k = 0; k < 9; k++) {
                *reinterpret_cast<uint32_t*>(row + 12 * k + 0) = trans[2 * k];
                *reinterpret_cast<uint16_t*>(row + 12 * k + 4) =
                    p.rows16[rbase + 2 * k];
                *reinterpret_cast<uint16_t*>(row + 12 * k + 6) =
                    p.rows16[rbase + 2 * k + 1];
                *reinterpret_cast<uint32_t*>(row + 12 * k + 8) =
                    trans[2 * k + 1];
            }
        }
    }
}


// ==================== the alias table generation ====================
// one thread per combo: the 18 successor transitions (shared by all slack
// rows) and the (s_max+1) Walker alias rows built from the rows16 cums.
//
// The alias row replaces the cumulative scan with O(1) sampling: entry
// {t u16, a u8} per rotation - draw column c uniform, accept c iff
// r < t_c, else the sample is a_c. The construction (integer Walker over
// the SAME u16 weights, 16.16 fixed point heights) keeps P(rot) = w/T to
// ~1e-5 - below the u16 quantization the rows16 mode already carries.
// t == 0 && a == 255 marks a never-visited row (all-zero cums).

// the Walker/Vose fill shared by the alias generators: 18 u16 weights ->
// 18 entries {threshold u16 | alias u8}. Accept c iff draw < t_c, else the
// sample is a_c. Integer 16.16 heights over the SAME u16 weights keep
// P(rot) = w/T to ~1e-5; t == 0 && a == 255 marks a never-visited row.
// A zero-weight column is always matched (its 65536 deficit exceeds the
// <= 9 rounding deficit of the whole row), so no draw can ever play it.
__device__ inline void VoseFill(const uint32_t w[18], uint32_t total,
                                uint32_t* row) {
    if (total == 0) {
        // never visited: every entry bails the walk
#pragma unroll
        for (int j = 0; j < 18; j++) {
            row[j] = 255u << 16;
        }
        return;
    }
    // heights in 16.16 fixed point, capacity 65536 per column,
    // sum 18 * 65536 (up to rounding <= 1 per column)
    uint32_t h[18];
#pragma unroll
    for (int j = 0; j < 18; j++) {
        h[j] = uint32_t((uint64_t(w[j]) * 18u * 65536u + total / 2) /
                        total);
    }
    // the walker fill (Vose): each underfull column borrows its
    // whole deficit from ONE overfull column (an overfull always
    // has >= 65536 >= the deficit), so a single alias pointer per
    // column suffices; an overfull that drops below capacity
    // becomes underfull itself and is processed the same way.
    // Defaults first (self-alias, own mass capped at 65535) - the
    // matched underfulls then only need their alias set; the
    // unmatched residue loses <= 18/65536 of the mass per row.
    uint32_t t_out[18];
    uint32_t a_out[18];
    int small[18];
    int large[18];
    int ns = 0;
    int nl = 0;
#pragma unroll
    for (int j = 0; j < 18; j++) {
        t_out[j] = h[j] >= 65536u ? 65535u : h[j];
        a_out[j] = uint32_t(j);
        if (h[j] >= 65536u) {
            large[nl++] = j;
        } else {
            small[ns++] = j;
        }
    }
    while (ns > 0 && nl > 0) {
        const int u = small[--ns];
        const int o = large[nl - 1];
        // t from the CURRENT height: a donor that dropped below
        // capacity and was re-queued owns only its post-donation
        // mass (the stale 65535 default would double count it)
        t_out[u] = h[u];
        a_out[u] = uint32_t(o);
        h[o] -= 65536u - h[u];
        if (h[o] < 65536u) {
            nl--;  // o drops to underfull: process it as a consumer
            small[ns++] = o;
        }
    }
#pragma unroll
    for (int j = 0; j < 18; j++) {
        row[j] = (a_out[j] << 16) | t_out[j];
    }
}


__global__ void GenAliasKernel(KernelParams p) {
    __shared__ uint8_t sh_em[kEmBytes];
    __shared__ uint8_t sh_conj[kConjBytes];
    __shared__ uint8_t sh_sym[kSymBytes];
    LoadTinyTables(sh_em, sh_conj, sh_sym, int(threadIdx.x), int(blockDim.x));
    __syncthreads();
    const TinyTables tt{sh_em, sh_conj, sh_sym};

    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t nu = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         nu < p.num_new; nu += stride) {
        const uint32_t old = p.old_of_new[nu];
        const uint32_t slot = old / 6;
        const uint8_t sym = uint8_t(old % 6);

        // the successor transitions (slack independent), in the
        // renumbered space
        uint32_t trans[18];
#pragma unroll
        for (int j = 0; j < 18; j++) {
            uint32_t nslot = slot;
            uint8_t nsym = sym;
            if (!DRotate(p, tt, nslot, nsym, uint8_t(j))) {
                trans[j] = kFusedIllegal;
                continue;
            }
            const uint32_t nold = nslot * 6 + nsym;
            const uint32_t nnew = p.new_of_old[nold];
            if (nnew == kNotUsable) {
                trans[j] = kFusedIllegal;
                continue;
            }
            const uint32_t ndist = p.dist[nold];
            trans[j] = (nnew << 8) | (ndist << 1) | 1u;
        }
#pragma unroll
        for (int j = 0; j < 18; j++) {
            p.trans[nu * 18 + j] = trans[j];
        }

        // the alias rows per slack
        for (uint32_t s = 0; s <= p.s_max; s++) {
            const size_t rbase = (size_t(old) * (p.s_max + 1) + s) * 18;
            uint32_t w[18];
            uint32_t total = 0;
            uint16_t prev = 0;
#pragma unroll
            for (int j = 0; j < 18; j++) {
                const uint16_t cum = p.rows16[rbase + j];
                w[j] = uint32_t(cum) - prev;
                prev = cum;
                total += w[j];
            }
            uint32_t* row = p.alias_rows + (nu * (p.s_max + 1) + s) * 18;
            VoseFill(w, total, row);
        }
    }
}


// ==================== the filtered alias table generation ====================
// one thread per usable combo: the same successor transitions as
// GenAliasKernel (slack and last independent), plus the (s_max+1) x 19
// masked rows built from rows16_f - which is ALREADY in the renumbered
// space, so no old->new row mapping is needed here.
__global__ void GenAliasFilteredKernel(KernelParams p) {
    __shared__ uint8_t sh_em[kEmBytes];
    __shared__ uint8_t sh_conj[kConjBytes];
    __shared__ uint8_t sh_sym[kSymBytes];
    LoadTinyTables(sh_em, sh_conj, sh_sym, int(threadIdx.x), int(blockDim.x));
    __syncthreads();
    const TinyTables tt{sh_em, sh_conj, sh_sym};

    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t nu = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         nu < p.num_new; nu += stride) {
        const uint32_t old = p.old_of_new[nu];
        const uint32_t slot = old / 6;
        const uint8_t sym = uint8_t(old % 6);

        // the successor transitions (slack and last independent), in the
        // renumbered space
        uint32_t trans[18];
#pragma unroll
        for (int j = 0; j < 18; j++) {
            uint32_t nslot = slot;
            uint8_t nsym = sym;
            if (!DRotate(p, tt, nslot, nsym, uint8_t(j))) {
                trans[j] = kFusedIllegal;
                continue;
            }
            const uint32_t nold = nslot * 6 + nsym;
            const uint32_t nnew = p.new_of_old[nold];
            if (nnew == kNotUsable) {
                trans[j] = kFusedIllegal;
                continue;
            }
            const uint32_t ndist = p.dist[nold];
            trans[j] = (nnew << 8) | (ndist << 1) | 1u;
        }
#pragma unroll
        for (int j = 0; j < 18; j++) {
            p.trans[nu * 18 + j] = trans[j];
        }

        // the masked alias rows per (slack, last)
        for (uint32_t s = 0; s <= p.s_max; s++) {
            for (int l = 0; l < kNumLast; l++) {
                const size_t rbase =
                    ((size_t(nu) * (p.s_max + 1) + s) * kNumLast + l) * 18;
                uint32_t w[18];
                uint32_t total = 0;
                uint16_t prev = 0;
#pragma unroll
                for (int j = 0; j < 18; j++) {
                    const uint16_t cum = p.rows16_f[rbase + j];
                    w[j] = uint32_t(cum) - prev;
                    prev = cum;
                    total += w[j];
                }
                uint32_t* row =
                    p.alias_rows +
                    ((size_t(nu) * (p.s_max + 1) + s) * kNumLast + l) * 18;
                VoseFill(w, total, row);
            }
        }
    }
}


// ==================== the bitmap merge (multi gpu) ====================
// ORs a chunk of a source bitmap into the primary bitmap, counting the
// bits that flip 0 -> 1 (the newly covered bits)
__global__ void OrCountKernel(unsigned long long* dst,
                               const unsigned long long* src, size_t words,
                               unsigned long long* flips) {
    __shared__ unsigned long long sh_sum;
    if (threadIdx.x == 0) {
        sh_sum = 0;
    }
    __syncthreads();
    unsigned long long local = 0;
    for (size_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const unsigned long long o = dst[i];
        const unsigned long long n = o | src[i];
        if (n != o) {
            dst[i] = n;
            local += __popcll(n ^ o);
        }
    }
    atomicAdd(&sh_sum, local);
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(flips, sh_sum);
    }
}


__global__ void PopcountKernel(const unsigned long long* bitmap, size_t words,
                                unsigned long long* out) {
    __shared__ unsigned long long sh_sum;
    if (threadIdx.x == 0) {
        sh_sum = 0;
    }
    __syncthreads();
    unsigned long long local = 0;
    for (size_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words;
         i += uint64_t(gridDim.x) * blockDim.x) {
        local += __popcll(bitmap[i]);
    }
    atomicAdd(&sh_sum, local);
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(out, sh_sum);
    }
}


// collects the unset bits of a (merged) bitmap as idx values, in arbitrary
// order - the --solve_tail trigger's collector. The caller passes the
// exact expected count (region_bits - distinct, both known) and the buffer
// is sized for it. `count` doubles as the GLOBAL write cursor (the caller
// memsets it to 0): atomicAdd returns the old value = the unique output
// slot. NOTE: this replaced a per-block __shared__ cursor - block-LOCAL,
// so every block that found bits wrote out[0], out[1], ... with its own
// counter and the blocks raced; only the last writer of each slot
// survived while the summed count stayed correct, so the host's
// got == expected check passed on a corrupted list. cap guards the buffer
// if the bitmap ever disagrees with the expected count.
__global__ void CollectUnhitKernel(const unsigned long long* bitmap,
                                   size_t words, unsigned long long cap,
                                   unsigned long long* out,
                                   unsigned long long* count) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t w = size_t(blockIdx.x) * blockDim.x + threadIdx.x; w < words;
         w += stride) {
        unsigned long long zeros = ~bitmap[w];
        while (zeros != 0) {
            const int pos = __ffsll(zeros) - 1;
            zeros &= zeros - 1;
            const unsigned long long i = atomicAdd(count, 1ULL);
            if (i < cap) {
                out[i] = w * 64 + static_cast<unsigned long long>(pos);
            }
        }
    }
}


// ==================== host side ====================

#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        const cudaError_t err = (call);                                     \
        if (err != cudaSuccess) {                                           \
            LOG_CRITICAL("cuda error:", cudaGetErrorString(err), "at",      \
                         #call);                                            \
        }                                                                   \
    } while (0)

double NowSecHost() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct DeviceBuffers {
    uint32_t* slot_move = nullptr;
    uint32_t* slot_image = nullptr;
    uint8_t* dist = nullptr;
    float* c = nullptr;
    uint16_t* rows16 = nullptr;
    float* rows32 = nullptr;
    uint8_t* fused = nullptr;
    uint32_t* alias_rows = nullptr;
    uint32_t* trans = nullptr;
    uint16_t* rows16_f = nullptr;  // generation input (filtered mode)
    uint32_t* new_of_old = nullptr;  // generation only (renumbering)
    uint32_t* old_of_new = nullptr;  // generation only (renumbering)
    unsigned long long* bitmap = nullptr;
    DeviceCounters* counters = nullptr;
    WalkRecord* records = nullptr;      // device 0 only (the dumps)
    unsigned long long* scratch = nullptr;  // device 0 only (merge staging)
    unsigned long long* scalar = nullptr;   // one u64 result per device
};

// one gpu: its own copy of the read only tables, its own bitmap and
// counters (the walk index ranges are split contiguously across devices)
struct DeviceContext {
    int device = 0;
    int num_blocks = 0;
    size_t bitmap_bytes = 0;
    DeviceBuffers buf;
    KernelParams params;
    DeviceCounters counters{};
};


constexpr int kBlockDim = 256;
constexpr size_t kMergeChunk = 256ull * 1024 * 1024;  // the merge staging size


void FillParams(KernelParams& p, const Prep& prep, const RunConfig& config,
                const DeviceBuffers& buf, uint64_t region_bits) {
    p = KernelParams{};
    p.seed = config.seed;
    p.x_slot = prep.x_slot;
    p.x_sym = prep.x_sym;
    p.x_new = prep.new_of_old[size_t(prep.x_slot) * 6 + prep.x_sym];
    p.solved_new = prep.new_of_old[0];  // solved = (slot 0, sym 0)
    p.num_new = prep.num_usable;
    p.early_marks = config.early_marks ? 1u : 0u;
    p.parity_x = prep.parity_x;
    p.s_max = uint32_t(prep.s_max);
    p.walk_len = uint32_t(config.walk_len);
    p.dist_solved = uint32_t(prep.dist_solved);
    p.permute = config.permute_index ? 1u : 0u;
    p.stride = uint32_t(corner::kNumSlots * 6);  // elements per s level: c[s][combo]
    p.region_bits = region_bits;
    p.region_eighth = kEdgeStates / 8;
    p.slot_move = buf.slot_move;
    p.slot_image = buf.slot_image;
    p.dist = buf.dist;
    p.c = buf.c;
    p.rows16 = buf.rows16;
    p.rows32 = buf.rows32;
    p.fused = buf.fused;
    p.alias_rows = buf.alias_rows;
    p.trans = buf.trans;
    p.filter_dup = prep.filter_dup ? 1u : 0u;
    p.rows16_f = buf.rows16_f;
    p.new_of_old = buf.new_of_old;
    p.old_of_new = buf.old_of_new;
    p.bitmap = buf.bitmap;
    p.counters = buf.counters;
}


void InitDevice(DeviceContext& ctx, int device, const Prep& prep,
                const RunConfig& config, uint64_t region_bits,
                bool is_primary) {
    ctx.device = device;
    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    const int blocks_per_sm =
        std::max(1, int(prop.maxThreadsPerMultiProcessor) / kBlockDim);
    ctx.num_blocks = int(prop.multiProcessorCount) * blocks_per_sm;
    ctx.bitmap_bytes = size_t(region_bits) / 8;

    // __constant__ memory is PER DEVICE - every gpu needs its own copy of
    // the tiny tables (the classic multi gpu gotcha: uploading them once
    // on device 0 leaves the other devices with zeroed constants and the
    // walk kernel reads out of bounds)
    CUDA_CHECK(cudaMemcpyToSymbol(c_em, em, sizeof(em)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_conj_rot, corner::conj_rot.data(),
                                  sizeof(c_conj_rot)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_sym_change, corner::sym_change.data(),
                                  sizeof(c_sym_change)));

    const size_t combos = size_t(corner::kNumSlots) * 6;
    const size_t num_new = prep.num_usable;  // the renumbered usable combos
    if (num_new == 0 || prep.new_of_old.empty() || prep.old_of_new.empty()) {
        LOG_CRITICAL("the prep has no renumbering - rebuild the prep cache");
    }
    const size_t fused_bytes = num_new * (prep.s_max + 1) * kFusedRowBytes;
    const size_t alias_alloc =
        num_new * (prep.s_max + 1) * (prep.filter_dup ? kNumLast : 1) * 18 *
        sizeof(uint32_t);
    const size_t alias_bytes = alias_alloc + num_new * 18 * sizeof(uint32_t);

    // the per device memory check: the alias/fused modes peak while
    // generating (rows16 + slot tables + the renumbering maps + the
    // generated table coexist), then free the generation inputs before
    // the bitmap is allocated - the peak is the max of the two phases
    size_t free_mem = 0;
    size_t total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    const size_t slot_tables =
        size_t(corner::kNumSlots) * kNumRot * sizeof(uint32_t) +
        size_t(corner::kNumSlots) * 6 * sizeof(uint32_t) + combos;
    const size_t renumber_maps =
        combos * sizeof(uint32_t) + num_new * sizeof(uint32_t);
    size_t need = ctx.bitmap_bytes + slot_tables;
    const bool filtered_alias =
        config.mode == kModeAlias && prep.filter_dup;
    need += config.mode == kModeRows16   ? prep.rows16.size() * 2
            : config.mode == kModeRows32 ? size_t(prep.rows32.size() * 4)
                                         : size_t(prep.c_float.size() * 4);
    if (config.mode == kModeFused) {
        const size_t gen_peak =
            fused_bytes + prep.rows16.size() * 2 + slot_tables + renumber_maps;
        need = std::max(gen_peak, fused_bytes + ctx.bitmap_bytes);
    } else if (config.mode == kModeAlias) {
        const size_t gen_input =
            filtered_alias ? prep.rows16_f.size() * 2 : prep.rows16.size() * 2;
        const size_t gen_peak =
            alias_bytes + gen_input + slot_tables + renumber_maps;
        need = std::max(gen_peak, alias_bytes + ctx.bitmap_bytes);
    }
    need += sizeof(DeviceCounters) + 8;
    if (is_primary) {
        need += kMergeChunk;
    }
    LOG_ALL("run: device", device, "-", prop.name, "-", prop.multiProcessorCount,
            "SMs,", ctx.num_blocks * kBlockDim, "threads in flight -",
            need / (1024 * 1024), "MiB needed of", free_mem / (1024 * 1024),
            "MiB free");
    if (need > free_mem) {
        LOG_CRITICAL("not enough memory on device", device, "(need",
                     need / (1024 * 1024), "MiB, free", free_mem / (1024 * 1024),
                     "MiB) - try --region_div 16, --sampling rows (the leaner",
                     "tables) or fewer --devices");
    }

    const size_t slot_move_count = size_t(corner::kNumSlots) * kNumRot;
    CUDA_CHECK(cudaMalloc(&ctx.buf.slot_move, slot_move_count * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(ctx.buf.slot_move, corner::slot_move.data(),
                          slot_move_count * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    const size_t slot_image_count = size_t(corner::kNumSlots) * 6;
    CUDA_CHECK(cudaMalloc(&ctx.buf.slot_image, slot_image_count * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(ctx.buf.slot_image, corner::slot_image.data(),
                          slot_image_count * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    const size_t combo_count = combos;
    CUDA_CHECK(cudaMalloc(&ctx.buf.dist, combo_count));
    CUDA_CHECK(cudaMemcpy(ctx.buf.dist, prep.dist.data(), combo_count,
                          cudaMemcpyHostToDevice));
    if (config.mode == kModeNaive) {
        CUDA_CHECK(cudaMalloc(&ctx.buf.c, prep.c_float.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(ctx.buf.c, prep.c_float.data(),
                              prep.c_float.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
    } else if (config.mode == kModeRows16 || config.mode == kModeFused ||
               (config.mode == kModeAlias && !prep.filter_dup)) {
        CUDA_CHECK(cudaMalloc(&ctx.buf.rows16, prep.rows16.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemcpy(ctx.buf.rows16, prep.rows16.data(),
                              prep.rows16.size() * sizeof(uint16_t),
                              cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMalloc(&ctx.buf.rows32, prep.rows32.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(ctx.buf.rows32, prep.rows32.data(),
                              prep.rows32.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
    }

    if (config.mode == kModeFused) {
        // generate the fused table on device, then free the generation
        // inputs - the walk kernel needs neither rows16 nor the corner
        // transition tables nor the renumbering maps afterwards
        const double t0 = NowSecHost();
        CUDA_CHECK(cudaMalloc(&ctx.buf.fused, fused_bytes));
        CUDA_CHECK(cudaMalloc(&ctx.buf.new_of_old, combos * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(ctx.buf.new_of_old, prep.new_of_old.data(),
                              combos * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&ctx.buf.old_of_new, num_new * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(ctx.buf.old_of_new, prep.old_of_new.data(),
                              num_new * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
        FillParams(ctx.params, prep, config, ctx.buf, region_bits);
        {
            KernelParams gen_params = ctx.params;
            gen_params.k0 = 0;
            gen_params.k1 = 0;
            GenFusedKernel<<<ctx.num_blocks, kBlockDim>>>(gen_params);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(ctx.buf.rows16));
        ctx.buf.rows16 = nullptr;
        CUDA_CHECK(cudaFree(ctx.buf.slot_move));
        ctx.buf.slot_move = nullptr;
        CUDA_CHECK(cudaFree(ctx.buf.slot_image));
        ctx.buf.slot_image = nullptr;
        CUDA_CHECK(cudaFree(ctx.buf.dist));
        ctx.buf.dist = nullptr;
        CUDA_CHECK(cudaFree(ctx.buf.new_of_old));
        ctx.buf.new_of_old = nullptr;
        CUDA_CHECK(cudaFree(ctx.buf.old_of_new));
        ctx.buf.old_of_new = nullptr;
        LOG_ALL("run: fused table generated on device", device, "in",
                NowSecHost() - t0, "s (", fused_bytes / (1024 * 1024), "MiB )");
    } else if (config.mode == kModeAlias) {
        // generate the alias rows + the per-combo transition table on
        // device, then free the generation inputs
        const double t0 = NowSecHost();
        const bool filtered = prep.filter_dup;
        const size_t alias_alloc =
            num_new * (prep.s_max + 1) * (filtered ? kNumLast : 1) * 18 *
            sizeof(uint32_t);
        CUDA_CHECK(cudaMalloc(&ctx.buf.alias_rows, alias_alloc));
        CUDA_CHECK(cudaMalloc(&ctx.buf.trans, num_new * 18 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&ctx.buf.new_of_old, combos * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(ctx.buf.new_of_old, prep.new_of_old.data(),
                              combos * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&ctx.buf.old_of_new, num_new * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(ctx.buf.old_of_new, prep.old_of_new.data(),
                              num_new * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
        if (filtered) {
            CUDA_CHECK(cudaMalloc(&ctx.buf.rows16_f,
                                  prep.rows16_f.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMemcpy(ctx.buf.rows16_f, prep.rows16_f.data(),
                                  prep.rows16_f.size() * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice));
        }
        FillParams(ctx.params, prep, config, ctx.buf, region_bits);
        {
            KernelParams gen_params = ctx.params;
            gen_params.k0 = 0;
            gen_params.k1 = 0;
            if (filtered) {
                GenAliasFilteredKernel<<<ctx.num_blocks, kBlockDim>>>(gen_params);
            } else {
                GenAliasKernel<<<ctx.num_blocks, kBlockDim>>>(gen_params);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        if (filtered) {
            CUDA_CHECK(cudaFree(ctx.buf.rows16_f));
            ctx.buf.rows16_f = nullptr;
        } else {
            CUDA_CHECK(cudaFree(ctx.buf.rows16));
            ctx.buf.rows16 = nullptr;
        }
        CUDA_CHECK(cudaFree(ctx.buf.slot_move));
        ctx.buf.slot_move = nullptr;
        CUDA_CHECK(cudaFree(ctx.buf.slot_image));
        ctx.buf.slot_image = nullptr;
        CUDA_CHECK(cudaFree(ctx.buf.dist));
        ctx.buf.dist = nullptr;
        CUDA_CHECK(cudaFree(ctx.buf.new_of_old));
        ctx.buf.new_of_old = nullptr;
        CUDA_CHECK(cudaFree(ctx.buf.old_of_new));
        ctx.buf.old_of_new = nullptr;
        LOG_ALL("run: alias tables generated on device", device, "in",
                NowSecHost() - t0, "s (", alias_alloc / (1024 * 1024),
                "MiB )");
    }

    CUDA_CHECK(cudaMalloc(&ctx.buf.bitmap, ctx.bitmap_bytes));
    CUDA_CHECK(cudaMemset(ctx.buf.bitmap, 0, ctx.bitmap_bytes));
    CUDA_CHECK(cudaMalloc(&ctx.buf.counters, sizeof(DeviceCounters)));
    CUDA_CHECK(cudaMemset(ctx.buf.counters, 0, sizeof(DeviceCounters)));
    CUDA_CHECK(cudaMalloc(&ctx.buf.scalar, sizeof(unsigned long long)));
    if (is_primary) {
        CUDA_CHECK(cudaMalloc(&ctx.buf.scratch, kMergeChunk));
    }
    FillParams(ctx.params, prep, config, ctx.buf, region_bits);
}


void FreeDevice(DeviceContext& ctx, bool is_primary) {
    CUDA_CHECK(cudaSetDevice(ctx.device));
    if (ctx.buf.records != nullptr) {
        CUDA_CHECK(cudaFree(ctx.buf.records));
    }
    if (is_primary && ctx.buf.scratch != nullptr) {
        CUDA_CHECK(cudaFree(ctx.buf.scratch));
    }
    CUDA_CHECK(cudaFree(ctx.buf.scalar));
    CUDA_CHECK(cudaFree(ctx.buf.counters));
    CUDA_CHECK(cudaFree(ctx.buf.bitmap));
    if (ctx.buf.c != nullptr) {
        CUDA_CHECK(cudaFree(ctx.buf.c));
    }
    if (ctx.buf.rows16 != nullptr) {
        CUDA_CHECK(cudaFree(ctx.buf.rows16));
    }
    if (ctx.buf.rows16_f != nullptr) {
        CUDA_CHECK(cudaFree(ctx.buf.rows16_f));
    }
    if (ctx.buf.rows32 != nullptr) {
        CUDA_CHECK(cudaFree(ctx.buf.rows32));
    }
    if (ctx.buf.fused != nullptr) {
        CUDA_CHECK(cudaFree(ctx.buf.fused));
    }
    if (ctx.buf.alias_rows != nullptr) {
        CUDA_CHECK(cudaFree(ctx.buf.alias_rows));
    }
    if (ctx.buf.trans != nullptr) {
        CUDA_CHECK(cudaFree(ctx.buf.trans));
    }
    if (ctx.buf.new_of_old != nullptr) {
        CUDA_CHECK(cudaFree(ctx.buf.new_of_old));
    }
    if (ctx.buf.old_of_new != nullptr) {
        CUDA_CHECK(cudaFree(ctx.buf.old_of_new));
    }
    CUDA_CHECK(cudaFree(ctx.buf.dist));
    CUDA_CHECK(cudaFree(ctx.buf.slot_image));
    CUDA_CHECK(cudaFree(ctx.buf.slot_move));
}


template <int Mode, int IW>
void LaunchRangeTempl(DeviceContext& ctx, uint64_t k0, uint64_t k1) {
    if (k0 >= k1) {
        return;
    }
    CUDA_CHECK(cudaSetDevice(ctx.device));
    KernelParams params = ctx.params;
    params.k0 = k0;
    params.k1 = k1;
    WalkKernel<Mode, IW><<<ctx.num_blocks, kBlockDim>>>(params);
    CUDA_CHECK(cudaGetLastError());
}


void LaunchRange(DeviceContext& ctx, const RunConfig& config, uint64_t k0,
                 uint64_t k1) {
    const int iw = config.interleave;
    const int mode = config.mode;
    if (mode == kModeRows16) {
        if (iw == 1) {
            LaunchRangeTempl<kModeRows16, 1>(ctx, k0, k1);
        } else if (iw == 2) {
            LaunchRangeTempl<kModeRows16, 2>(ctx, k0, k1);
        } else {
            LaunchRangeTempl<kModeRows16, 4>(ctx, k0, k1);
        }
    } else if (mode == kModeRows32) {
        LaunchRangeTempl<kModeRows32, 1>(ctx, k0, k1);
    } else if (mode == kModeNaive) {
        LaunchRangeTempl<kModeNaive, 1>(ctx, k0, k1);
    } else if (mode == kModeFused) {
        if (iw == 1) {
            LaunchRangeTempl<kModeFused, 1>(ctx, k0, k1);
        } else if (iw == 2) {
            LaunchRangeTempl<kModeFused, 2>(ctx, k0, k1);
        } else {
            LaunchRangeTempl<kModeFused, 4>(ctx, k0, k1);
        }
    } else {
        if (iw == 1) {
            LaunchRangeTempl<kModeAlias, 1>(ctx, k0, k1);
        } else if (iw == 2) {
            LaunchRangeTempl<kModeAlias, 2>(ctx, k0, k1);
        } else if (iw == 4) {
            LaunchRangeTempl<kModeAlias, 4>(ctx, k0, k1);
        } else {
            LaunchRangeTempl<kModeAlias, 8>(ctx, k0, k1);
        }
    }
}


// ORs the primary bitmap with a source bitmap (on src_device, possibly
// the primary itself), chunkwise through the primary's scratch buffer
// (cudaMemcpyPeer routes over p2p when available, through the host
// otherwise), counting the newly covered bits. THE DESTINATION OFFSET
// MATTERS: every chunk must OR into its own offset of the primary bitmap
// (a missing offset folds the whole source into the first chunk and
// corrupts the merged distinct).
uint64_t ChunkedOrIntoPrimary(DeviceContext& primary, int src_device,
                               const unsigned long long* src) {
    CUDA_CHECK(cudaSetDevice(primary.device));
    CUDA_CHECK(cudaMemset(primary.buf.scalar, 0, sizeof(unsigned long long)));
    const int merge_blocks =
        std::max(1, int(kMergeChunk / 8 / kBlockDim / 32));
    for (size_t off = 0; off < primary.bitmap_bytes; off += kMergeChunk) {
        const size_t now = std::min(kMergeChunk, primary.bitmap_bytes - off);
        CUDA_CHECK(cudaMemcpyPeer(primary.buf.scratch, primary.device,
                                  reinterpret_cast<const uint8_t*>(src) + off,
                                  src_device, now));
        OrCountKernel<<<merge_blocks, kBlockDim>>>(
            primary.buf.bitmap + off / 8, primary.buf.scratch, now / 8,
            primary.buf.scalar);
        CUDA_CHECK(cudaGetLastError());
    }
    unsigned long long flips = 0;
    CUDA_CHECK(cudaMemcpy(&flips, primary.buf.scalar, sizeof(flips),
                          cudaMemcpyDeviceToHost));
    return uint64_t(flips);
}


// ORs the bitmaps of devices 1..n-1 into device 0 and returns the number
// of newly covered bits
uint64_t MergeBitmaps(std::vector<DeviceContext>& devices) {
    uint64_t flips_total = 0;
    for (size_t g = 1; g < devices.size(); g++) {
        flips_total += ChunkedOrIntoPrimary(devices[0], devices[g].device,
                                            devices[g].buf.bitmap);
    }
    return flips_total;
}


// full popcount of a device's bitmap (the final cross check)
uint64_t PopcountBitmap(DeviceContext& ctx) {
    CUDA_CHECK(cudaSetDevice(ctx.device));
    CUDA_CHECK(cudaMemset(ctx.buf.scalar, 0, sizeof(unsigned long long)));
    const size_t words = ctx.bitmap_bytes / 8;
    // enough blocks to saturate: ~4 words per thread
    const int blocks = std::max(1, int(std::min<size_t>(words / (kBlockDim * 4),
                                                         4 * ctx.num_blocks)));
    PopcountKernel<<<blocks, kBlockDim>>>(ctx.buf.bitmap, words, ctx.buf.scalar);
    CUDA_CHECK(cudaGetLastError());
    unsigned long long out = 0;
    CUDA_CHECK(cudaMemcpy(&out, ctx.buf.scalar, sizeof(out),
                          cudaMemcpyDeviceToHost));
    return uint64_t(out);
}

// the --solve_tail trigger's collector: the unhit idxs of the primary
// (merged) bitmap, exact count known up front
std::vector<uint64_t> CollectUnhit(DeviceContext& primary, uint64_t count) {
    std::vector<uint64_t> idxs(count);
    if (count == 0) {
        return idxs;
    }
    CUDA_CHECK(cudaSetDevice(primary.device));
    unsigned long long* out = nullptr;
    unsigned long long* dev_count = nullptr;
    CUDA_CHECK(cudaMalloc(&out, count * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&dev_count, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(dev_count, 0, sizeof(unsigned long long)));
    const size_t words = primary.bitmap_bytes / 8;
    const int blocks = std::max(1, int(std::min<size_t>(words / (kBlockDim * 4),
                                                         4 * primary.num_blocks)));
    CollectUnhitKernel<<<blocks, kBlockDim>>>(primary.buf.bitmap, words, count,
                                              out, dev_count);
    CUDA_CHECK(cudaGetLastError());
    unsigned long long got = 0;
    CUDA_CHECK(cudaMemcpy(&got, dev_count, sizeof(got),
                          cudaMemcpyDeviceToHost));
    if (got != count) {
        LOG_CRITICAL("collected", uint64_t(got), "unhit, expected", count);
    }
    CUDA_CHECK(cudaMemcpy(idxs.data(), out, count * sizeof(uint64_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(out));
    CUDA_CHECK(cudaFree(dev_count));
    // regression guard for the collection race this fixed: unset bitmap
    // positions are pairwise distinct, so duplicates in the list mean the
    // write cursor raced again (the racy list was 1 real idx + 68 zeros)
    std::sort(idxs.begin(), idxs.end());
    if (std::adjacent_find(idxs.begin(), idxs.end()) != idxs.end()) {
        LOG_CRITICAL("collected unhit list contains duplicate idx values");
    }
    return idxs;
}


template <int Mode>
void RunDumpRangeTempl(DeviceContext& primary, const RunConfig& config,
                       std::vector<WalkRecord>& host_out) {
    CUDA_CHECK(cudaSetDevice(primary.device));
    // failed walks never write their record - zero the buffer so the dump
    // stays deterministic and detectably wrong
    CUDA_CHECK(cudaMalloc(&primary.buf.records,
                          sizeof(WalkRecord) * size_t(config.dump_walks_count)));
    CUDA_CHECK(cudaMemset(primary.buf.records, 0,
                          sizeof(WalkRecord) * size_t(config.dump_walks_count)));
    KernelParams params = primary.params;
    params.k0 = 0;
    params.k1 = config.dump_walks_count;
    DumpKernel<Mode><<<primary.num_blocks, kBlockDim>>>(params, primary.buf.records);
    CUDA_CHECK(cudaGetLastError());
    host_out.resize(size_t(config.dump_walks_count));
    CUDA_CHECK(cudaMemcpy(host_out.data(), primary.buf.records,
                          sizeof(WalkRecord) * size_t(config.dump_walks_count),
                          cudaMemcpyDeviceToHost));
}


void RunDumpRange(DeviceContext& primary, const RunConfig& config,
                  std::vector<WalkRecord>& host_out) {
    if (config.mode == kModeRows16) {
        RunDumpRangeTempl<kModeRows16>(primary, config, host_out);
    } else if (config.mode == kModeRows32) {
        RunDumpRangeTempl<kModeRows32>(primary, config, host_out);
    } else if (config.mode == kModeNaive) {
        RunDumpRangeTempl<kModeNaive>(primary, config, host_out);
    } else if (config.mode == kModeFused) {
        RunDumpRangeTempl<kModeFused>(primary, config, host_out);
    } else {
        RunDumpRangeTempl<kModeAlias>(primary, config, host_out);
    }
}

}  // namespace


std::vector<uint64_t> RunSampling(const Prep& prep, const RunConfig& config) {
    // input validation (the prep scalars were checked when built)
    const uint64_t region_bits = kEdgeStates / uint64_t(config.region_div);
    if (region_bits == 0 || region_bits % 64 != 0) {
        LOG_CRITICAL("region_div", config.region_div,
                     "does not divide the index range into whole words");
    }
    if (config.mode == kModeRows16 && prep.rows16.empty()) {
        LOG_CRITICAL("rows16 sampling needs the rows prep table");
    }
    if (config.mode == kModeRows32 && prep.rows32.empty()) {
        LOG_CRITICAL("rows32 sampling needs the rows32 prep table");
    }
    if (config.mode == kModeNaive && prep.c_float.empty()) {
        LOG_CRITICAL("naive sampling needs the float C prep table");
    }
    if (config.mode == kModeFused && prep.rows16.empty()) {
        LOG_CRITICAL("fused sampling needs the rows prep table (it is "
                     "repackaged into the fused rows on device)");
    }
    if (config.mode == kModeAlias && prep.rows16.empty() &&
        !prep.filter_dup) {
        LOG_CRITICAL("alias sampling needs the rows prep table (the alias "
                     "rows are built from its cums on device)");
    }
    if (config.mode == kModeAlias && prep.filter_dup &&
        prep.rows16_f.empty()) {
        LOG_CRITICAL("filtered alias sampling needs the rows16_f prep table");
    }
    if (config.interleave != 1 && config.interleave != 2 &&
        config.interleave != 4 && config.interleave != 8) {
        LOG_CRITICAL("interleave must be 1, 2, 4 or 8");
    }
    if (config.interleave == 8 && config.mode != kModeAlias) {
        LOG_CRITICAL("--interleave 8 is only supported for --sampling alias");
    }
    if (config.interleave != 1 &&
        (config.mode == kModeRows32 || config.mode == kModeNaive)) {
        LOG_WARNING("--interleave only affects the rows16/fused/alias modes - "
                    "ignoring it");
    }
    if (config.permute_index &&
        std::gcd(kIndexPermuteMul, kEdgeStates) != 1) {
        LOG_CRITICAL("the index permutation is not a bijection");
    }

    // ==================== device selection + uploads ====================
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count <= 0) {
        LOG_CRITICAL("no cuda device found");
    }
    int num_devices = config.num_devices > 0 ? config.num_devices : device_count;
    if (num_devices > device_count) {
        LOG_WARNING("--devices", num_devices, "but only", device_count,
                    "present - using", device_count);
        num_devices = device_count;
    }

    CUDA_CHECK(cudaSetDevice(0));

    std::vector<DeviceContext> devices{size_t(num_devices)};
    for (int g = 0; g < num_devices; g++) {
        InitDevice(devices[size_t(g)], g, prep, config, region_bits, g == 0);
    }

    LOG_ALL("run: k", config.k, "- seed", config.seed, "- mode",
            config.mode == kModeRows16 ? "rows16"
            : config.mode == kModeRows32 ? "rows32"
            : config.mode == kModeNaive ? "naive"
            : config.mode == kModeFused ? "fused" : "alias",
            "- interleave", config.interleave, "- region 1/",
            config.region_div, "(",
            region_bits / 8 / (1024 * 1024), "MiB bitmap) - permute_index",
            config.permute_index ? 1 : 0, "-", num_devices, "gpu(s)");

    // ==================== the walk dump (validation artifact) ====================
    // device 0 only - the walks are pure functions of the walk index, so
    // the dump is exactly what any run with this seed samples first
    if (config.dump_walks_count > 0) {
        if (config.dump_walks_count > 100000000ULL) {
            LOG_CRITICAL("--dump_walks is capped at 1e8 records");
        }
        std::vector<WalkRecord> records;
        const double t0 = NowSecHost();
        RunDumpRange(devices[0], config, records);
        LOG_ALL("run: dumped", records.size(), "walks in", NowSecHost() - t0, "s");
        SaveFileAtomic("walk dump", config.dump_walks_path,
                       [&](std::FILE* file) {
                           return std::fwrite(records.data(), sizeof(WalkRecord),
                                              records.size(), file) == records.size();
                       });
    }

    // ==================== the checkpointed sampling loop ====================
    // each segment [prev, target) is split into contiguous chunks, one per
    // device; the counters sum and the bitmaps merge (flip counting), so
    // the checkpoint values are exactly those of a single gpu run with the
    // same seed and k
    uint64_t global_distinct = 0;      // multi gpu: popcount of the merged bitmap
    uint64_t prev_primary_distinct = 0;  // device 0's incremental counter at the previous checkpoint
    DeviceCounters totals{};             // the summed counters over all checkpoints
    const double t_start = NowSecHost();
    uint64_t done = 0;
    uint64_t next_cp = config.checkpoint_base;
    double rate = 0;  // walks/s, measured per segment (sizes the next one)
    std::vector<uint64_t> tail_unhit;  // non-empty = the solve_tail trigger fired
    bool full_coverage = false;
    while (done < config.k) {
        // the segment: ~one sync period of walking (sized from the measured
        // rate), snapped to the next geometric checkpoint while those are
        // denser than the period - the doubling points stay exact in the
        // log. sync_period 0 = only the geometric checkpoints.
        uint64_t seg_walks =
            config.sync_period_s <= 0
                ? ~0ULL
                : (rate > 0 ? uint64_t(rate * config.sync_period_s)
                            : config.checkpoint_base);
        if (config.sync_period_s > 0) {
            seg_walks = std::max<uint64_t>(seg_walks, config.checkpoint_base);
        }
        uint64_t target = std::min(config.k, done + seg_walks);
        if (target == done) {  // the rate roundoff: still make progress
            target = std::min(config.k, done + config.checkpoint_base);
        }
        if (next_cp > done && next_cp <= target) {
            target = next_cp;  // snap to the pending doubling point
        }
        const uint64_t prev = done;
        const double t_seg = NowSecHost();

        const uint64_t segment = target - prev;
        const uint64_t chunk = (segment + num_devices - 1) / num_devices;
        for (int g = 0; g < num_devices; g++) {
            const uint64_t lo = prev + uint64_t(g) * chunk;
            const uint64_t hi = std::min(target, lo + chunk);
            LaunchRange(devices[size_t(g)], config, lo, hi);
        }
        DeviceCounters merged{};
        for (int g = 0; g < num_devices; g++) {
            CUDA_CHECK(cudaSetDevice(devices[size_t(g)].device));
            CUDA_CHECK(cudaDeviceSynchronize());
            DeviceCounters part{};
            CUDA_CHECK(cudaMemcpy(&part, devices[size_t(g)].buf.counters,
                                  sizeof(DeviceCounters), cudaMemcpyDeviceToHost));
            merged.hits += part.hits;
            merged.distinct += part.distinct;  // multi gpu: only device 0's delta is used below
            merged.bad_end += part.bad_end;
            merged.bad_parity += part.bad_parity;
            merged.bad_row += part.bad_row;
            merged.early_marks += part.early_marks;
            for (int i = 0; i < 8; i++) {
                merged.region[i] += part.region[i];
            }
            devices[size_t(g)].counters = part;  // for the final per device check
        }
        done = target;
        if (done >= next_cp) {
            next_cp = std::max(next_cp * 2, done);
        }
        // the device counters accumulate across the whole run: the last
        // checkpoint's merged values ARE the grand totals
        totals = merged;

        uint64_t distinct = 0;
        if (num_devices == 1) {
            distinct = uint64_t(merged.distinct);
        } else {
            // exact distinct: the merged bitmap's new bits since the last
            // checkpoint = device 0's own new first-sets + the merge flips
            const uint64_t flips = MergeBitmaps(devices);
            const uint64_t primary_new =
                uint64_t(devices[0].counters.distinct) - prev_primary_distinct;
            distinct = global_distinct + primary_new + flips;
            global_distinct = distinct;
            prev_primary_distinct = uint64_t(devices[0].counters.distinct);
        }

        const double seg = NowSecHost() - t_seg;
        const double total = NowSecHost() - t_start;
        // unconditional: a tiny bootstrap segment must still report its
        // (huge) rate, else the segments never grow past checkpoint_base
        rate = double(done - prev) / std::max(seg, 1e-9);
        const double expected_distinct =
            double(region_bits) * (1.0 - std::exp(-double(merged.hits) /
                                                  double(region_bits)));
        LOG_ALL("checkpoint: k", done,
                "hits", merged.hits,
                "distinct", distinct,
                "expected_uniform", uint64_t(expected_distinct),
                "region", merged.region[0], merged.region[1], merged.region[2],
                merged.region[3], merged.region[4], merged.region[5],
                merged.region[6], merged.region[7],
                "walks_per_s_segment", uint64_t(double(done - prev) / std::max(seg, 1e-9)),
                "walks_per_s_total", uint64_t(double(done) / std::max(total, 1e-9)),
                "bad_end", merged.bad_end, "bad_parity", merged.bad_parity,
                "bad_row", merged.bad_row, "early_marks", merged.early_marks,
                "unhit", region_bits - distinct);

        // the early exits: full coverage, or the solve_tail trigger
        const uint64_t unhit = region_bits - distinct;
        if (unhit == 0) {
            full_coverage = true;
            LOG_ALL("run: FULL COVERAGE at k", done,
                    "- every compatible state is witnessed, no solves needed");
            break;
        }
        if (config.solve_tail > 0 && unhit <= config.solve_tail) {
            LOG_ALL("run: tail trigger - unhit", unhit, "<= solve_tail",
                    config.solve_tail, "at k", done,
                    "- collecting for the exact solve");
            tail_unhit = CollectUnhit(devices[0], unhit);
            break;
        }
    }

    // ==================== the final cross check ====================
    // full popcount vs the incremental counters, on fresh counter reads
    // (the dump kernel also sets bits - its walks are a subset of the
    // run's). Devices >= 1 still own their bitmaps (the merge only ever
    // ORs INTO device 0), so their popcount must equal their own
    // incremental counter. Device 0's bitmap is the merged union once any
    // multi-gpu checkpoint has run (k > 0): then its popcount must equal
    // the merged distinct accounting; with a single gpu (or a dump-only
    // run, k == 0) it is still device 0's own and is checked against its
    // own counter.
    for (int g = num_devices == 1 ? 0 : 1; g < num_devices; g++) {
        CUDA_CHECK(cudaSetDevice(devices[size_t(g)].device));
        DeviceCounters part{};
        CUDA_CHECK(cudaMemcpy(&part, devices[size_t(g)].buf.counters,
                              sizeof(DeviceCounters), cudaMemcpyDeviceToHost));
        devices[size_t(g)].counters = part;
        const uint64_t pc = PopcountBitmap(devices[size_t(g)]);
        if (pc != uint64_t(part.distinct)) {
            LOG_CRITICAL("device", g, ": bitmap popcount", pc,
                         "!= the incremental distinct counter",
                         uint64_t(part.distinct));
        }
    }

    uint64_t final_distinct = 0;
    {
        CUDA_CHECK(cudaSetDevice(devices[0].device));
        DeviceCounters primary{};
        CUDA_CHECK(cudaMemcpy(&primary, devices[0].buf.counters,
                              sizeof(DeviceCounters), cudaMemcpyDeviceToHost));
        devices[0].counters = primary;
        const uint64_t pc = PopcountBitmap(devices[0]);
        const bool merged = num_devices > 1 && config.k > 0;
        final_distinct = merged ? global_distinct : uint64_t(primary.distinct);
        if (pc != final_distinct) {
            LOG_CRITICAL("device 0: bitmap popcount", pc, "!=",
                         merged ? "the merged distinct" : "the incremental counter",
                         final_distinct);
        }
        // the merge self test: the chunked OR path applied to device 0's
        // own bitmap must be a no-op - this exercises the exact
        // memcpyPeer + offset plumbing on every machine and would have
        // caught the missing destination offset bug on a single gpu too
        const uint64_t self_flips =
            ChunkedOrIntoPrimary(devices[0], devices[0].device, devices[0].buf.bitmap);
        if (self_flips != 0) {
            LOG_CRITICAL("merge self test: the chunked OR path set", self_flips,
                         "new bits on a self merge - it must be a no-op (a "
                         "destination offset is wrong)");
        }
        LOG_ALL("run: merge self test passed (0 flips)");
    }
    LOG_ALL("run: done -", done, "of", config.k, "walks,",
            uint64_t(totals.hits), "hits,", final_distinct, "distinct bits,",
            uint64_t(totals.bad_end + totals.bad_parity + totals.bad_row),
            "violations (all per device bitmap checks passed)");
    if (config.solve_tail > 0 && tail_unhit.empty() && !full_coverage) {
        LOG_WARNING("run: k", config.k, "reached with",
                    region_bits - final_distinct,
                    "unhit remaining (above --solve_tail",
                    config.solve_tail,
                    ") - raise --k, or the count has saturated (a floor:",
                    "hub-compatible states too deep for the walk length)");
    }

    // ==================== the bitmap dump ====================
    // device 0's bitmap is the merged global bitmap after the loop
    if (!config.dump_bitmap_path.empty()) {
        DeviceContext& primary = devices[0];
        const size_t bytes = primary.bitmap_bytes;
        const size_t chunk = 256ull * 1024 * 1024;
        std::vector<uint64_t> host(std::min(chunk, bytes) / 8 + 1);
        SaveFileAtomic("bitmap dump", config.dump_bitmap_path,
                       [&](std::FILE* file) {
                            for (size_t off = 0; off < bytes; off += chunk) {
                                const size_t now = std::min(chunk, bytes - off);
                                CUDA_CHECK(cudaMemcpy(host.data(),
                                                      reinterpret_cast<uint8_t*>(primary.buf.bitmap) + off,
                                                      now, cudaMemcpyDeviceToHost));
                                if (std::fwrite(host.data(), 1, now, file) != now) {
                                    return false;
                                }
                            }
                            return true;
                       });
    }

    for (int g = 0; g < num_devices; g++) {
        FreeDevice(devices[size_t(g)], g == 0);
    }
    return tail_unhit;
}

}  // namespace edgecov
