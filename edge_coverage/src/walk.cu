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
// the tiny tables live IN constant memory; the big ones are raw device
// pointers passed through the kernel params (which sit in the constant
// bank as well)

__constant__ uint8_t c_em[kNumRot * 24];       // [rot][2*slot + marker]
__constant__ uint8_t c_conj_rot[6 * kNumRot];  // [sym][std rot]
__constant__ uint8_t c_sym_change[32 * 6];     // [change][sym]

struct DeviceCounters {
    // unsigned long long (not uint64_t): the device atomics only overload
    // unsigned long long on lp64 hosts
    unsigned long long hits;
    unsigned long long distinct;
    unsigned long long bad_end;
    unsigned long long bad_parity;
    unsigned long long bad_row;
    unsigned long long region[8];
};

struct KernelParams {
    uint64_t seed;
    uint64_t k0;
    uint64_t k1;
    uint32_t x_slot;
    uint32_t x_sym;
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
    unsigned long long* bitmap;
    DeviceCounters* counters;
};


// the device twin of corner::Rotate: 3 lookups (conj_rot -> slot_move ->
// sym_change; slot_image only for stabilizer successors, ~3%)
__device__ inline bool DRotate(const KernelParams& p, uint32_t& slot,
                               uint8_t& sym, uint8_t rot) {
    rot = c_conj_rot[size_t(sym) * kNumRot + rot];
    const uint32_t packed = p.slot_move[size_t(slot) * kNumRot + rot];
    if (packed == corner::kIllegalMove) {
        return false;
    }
    const uint32_t next = packed & corner::kSlotIdMask;
    const uint8_t sh =
        c_sym_change[size_t((packed >> 22) & 31) * corner::kNumSym + sym];
    sym = uint8_t(sh & 7);
    const uint8_t h = uint8_t(sh >> 3);
    slot = h != 0 ? p.slot_image[size_t(next) * corner::kNumSym + h] : next;
    return true;
}


// runs one walk (a pure function of (seed, walk_idx)); records it into
// rec when rec != nullptr (the dumps). sh_hits / sh_region are shared
// block accumulators (null in the dump kernel).
template <int Mode>
__device__ void RunWalk(const KernelParams& p, uint64_t walk_idx,
                        WalkRecord* rec, unsigned long long* sh_hits,
                        unsigned long long* sh_region) {
    WalkRng rng;
    rng.Init(p.seed, walk_idx);

    uint32_t slot = 0;  // the solved corner state
    uint8_t sym = 0;
    uint32_t s = p.s_max;
    int dist_v = int(p.dist_solved);  // dist[solved], carried in a register
    uint8_t e[kNumEdges];
#pragma unroll
    for (int i = 0; i < kNumEdges; i++) {
        e[i] = uint8_t(2 * i);  // solved: piece i at slot i, marker 0
    }

    for (uint32_t step = 0; step < p.walk_len; step++) {
        const uint64_t draw = rng.Next();
        uint8_t rot;

        // table inconsistency guard: with consistent tables s stays in
        // [0, s_max] (a move is only picked when its remaining slack is
        // valid) - a corrupted table would underflow s and the row index
        // below would read out of bounds, so degrade to a counted violation
        if (int(s) < 0 || int(s) > int(p.s_max)) {
            atomicAdd(&p.counters->bad_row, 1);
            return;
        }

        if (Mode == kModeRows16 || Mode == kModeRows32) {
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
                    return;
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
                    return;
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
        } else {
            // naive: the doc's walk verbatim - the 18 weights C[u][t] from
            // the float table, then a draw over their sum
            float cum[18];
            float acc = 0;
            for (int r_i = 0; r_i < kNumRot; r_i++) {
                float w = 0;
                uint32_t uslot = slot;
                uint8_t usym = sym;
                if (DRotate(p, uslot, usym, uint8_t(r_i))) {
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
                return;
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
        }

        // the successor of the chosen rotation (never illegal: rows are
        // flat over illegal moves, naive weights are 0 - defensive check)
        uint32_t nslot = slot;
        uint8_t nsym = sym;
        if (!DRotate(p, nslot, nsym, rot)) {
            atomicAdd(&p.counters->bad_row, 1);
            return;
        }
        const size_t u = size_t(nslot) * 6 + nsym;
        const int dist_u = int(p.dist[u]);
        s = int(s) - 1 - dist_u + dist_v;  // never negative: w > 0 only if t >= 0
        dist_v = dist_u;
        slot = nslot;
        sym = nsym;
        if (rec != nullptr) {
            rec->moves[step] = rot;
        }
        const uint8_t* emr = c_em + size_t(rot) * 24;
#pragma unroll
        for (int i = 0; i < kNumEdges; i++) {
            e[i] = emr[e[i]];
        }
    }

    // ==================== the walk end ====================
    if (slot != p.x_slot || sym != p.x_sym || s != 0) {
        atomicAdd(&p.counters->bad_end, 1);
        return;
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
        const uint64_t old = atomicOr(&p.bitmap[w], bit);
        if (!(old & bit)) {
            atomicAdd(&p.counters->distinct, 1);
        }
    }
    if (rec != nullptr) {
#pragma unroll
        for (int i = 0; i < kNumEdges; i++) {
            rec->e[i] = e[i];
        }
        rec->slot = slot;
        rec->sym = sym;
        rec->s = uint8_t(s);
        rec->parity = uint8_t(parity);
        rec->reserved = 0;
        rec->reserved2 = 0;
        rec->idx = ridx;
    }
}


template <int Mode>
__global__ void WalkKernel(KernelParams p) {
    __shared__ unsigned long long sh_hits;
    __shared__ unsigned long long sh_region[8];
    if (threadIdx.x == 0) {
        sh_hits = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            sh_region[i] = 0;
        }
    }
    __syncthreads();
    const uint64_t count = p.k1 - p.k0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        RunWalk<Mode>(p, p.k0 + i, nullptr, &sh_hits, sh_region);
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


template <int Mode>
__global__ void DumpKernel(KernelParams p, WalkRecord* out) {
    const uint64_t count = p.k1 - p.k0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        RunWalk<Mode>(p, p.k0 + i, &out[i], nullptr, nullptr);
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

    // the per device memory check
    size_t free_mem = 0;
    size_t total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    size_t need = ctx.bitmap_bytes + sizeof(DeviceCounters) + 8;
    need += size_t(corner::kNumSlots) * kNumRot * sizeof(uint32_t);
    need += size_t(corner::kNumSlots) * 6 * sizeof(uint32_t);
    need += size_t(corner::kNumSlots) * 6;
    need += config.mode == kModeRows16   ? prep.rows16.size() * 2
           : config.mode == kModeRows32  ? size_t(prep.rows32.size() * 4)
                                         : size_t(prep.c_float.size() * 4);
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
                     "MiB) - try --region_div 16 or fewer --devices");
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
    const size_t combo_count = size_t(corner::kNumSlots) * 6;
    CUDA_CHECK(cudaMalloc(&ctx.buf.dist, combo_count));
    CUDA_CHECK(cudaMemcpy(ctx.buf.dist, prep.dist.data(), combo_count,
                          cudaMemcpyHostToDevice));
    if (config.mode == kModeNaive) {
        CUDA_CHECK(cudaMalloc(&ctx.buf.c, prep.c_float.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(ctx.buf.c, prep.c_float.data(),
                              prep.c_float.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
    } else if (config.mode == kModeRows16) {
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
    if (ctx.buf.rows32 != nullptr) {
        CUDA_CHECK(cudaFree(ctx.buf.rows32));
    }
    CUDA_CHECK(cudaFree(ctx.buf.dist));
    CUDA_CHECK(cudaFree(ctx.buf.slot_image));
    CUDA_CHECK(cudaFree(ctx.buf.slot_move));
}


template <int Mode>
void LaunchRange(DeviceContext& ctx, uint64_t k0, uint64_t k1) {
    if (k0 >= k1) {
        return;
    }
    CUDA_CHECK(cudaSetDevice(ctx.device));
    KernelParams params = ctx.params;
    params.k0 = k0;
    params.k1 = k1;
    WalkKernel<Mode><<<ctx.num_blocks, kBlockDim>>>(params);
    CUDA_CHECK(cudaGetLastError());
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


template <int Mode>
void RunDumpRange(DeviceContext& primary, const RunConfig& config,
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

}  // namespace


void RunSampling(const Prep& prep, const RunConfig& config) {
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
        LOG_CRITICAL("rows32 sampling needs the rows prep table");
    }
    if (config.mode == kModeNaive && prep.c_float.empty()) {
        LOG_CRITICAL("naive sampling needs the float C prep table");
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
            : config.mode == kModeRows32 ? "rows32" : "naive",
            "- region 1/", config.region_div, "(",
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
        if (config.mode == kModeRows16) {
            RunDumpRange<kModeRows16>(devices[0], config, records);
        } else if (config.mode == kModeRows32) {
            RunDumpRange<kModeRows32>(devices[0], config, records);
        } else {
            RunDumpRange<kModeNaive>(devices[0], config, records);
        }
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
    while (done < config.k) {
        uint64_t target = std::min(config.k, next_cp);
        if (target == done) {  // checkpoint_base > k: still make progress
            target = config.k;
        }
        const uint64_t prev = done;
        const double t_seg = NowSecHost();

        const uint64_t segment = target - prev;
        const uint64_t chunk = (segment + num_devices - 1) / num_devices;
        for (int g = 0; g < num_devices; g++) {
            const uint64_t lo = prev + uint64_t(g) * chunk;
            const uint64_t hi = std::min(target, lo + chunk);
            if (config.mode == kModeRows16) {
                LaunchRange<kModeRows16>(devices[size_t(g)], lo, hi);
            } else if (config.mode == kModeRows32) {
                LaunchRange<kModeRows32>(devices[size_t(g)], lo, hi);
            } else {
                LaunchRange<kModeNaive>(devices[size_t(g)], lo, hi);
            }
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
                "bad_row", merged.bad_row);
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
    LOG_ALL("run: done -", config.k, "walks,",
            uint64_t(totals.hits), "hits,", final_distinct, "distinct bits,",
            uint64_t(totals.bad_end + totals.bad_parity + totals.bad_row),
            "violations (all per device bitmap checks passed)");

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
}

}  // namespace edgecov
