#pragma once
#include <atomic>
#include <vector>

#include "cube.hpp"
#include "logger.hpp"


namespace transposition_table {
enum class InTT : uint8_t {
    kTrue,
    kFalse,
    kCollision,
    kHighDepth
};


// one entry: two 64-bit words. w0 carries the packed state's low word and
// the DOUBLED depth in the top byte, w1 the packed high word. Identity is a
// full comparison of both words (the state is stored itself, not hashed),
// so - unlike the old single word tt - it is exact regardless of size.
struct Entry {
    uint64_t w0;
    uint64_t w1;
};
constexpr Entry kDefaultTTEntry = {~uint64_t(0), ~uint64_t(0)};
// the state part of w0 (everything except the depth byte)
constexpr uint64_t kStateMask = (1ULL << 56) - 1;
// the marker between the EMPTY->final transition of an entry: no real entry
// ever has bit 50 set (pairs[1] < 528 keeps bits 50..55 of the state zero)
// and it differs from the all-ones EMPTY marker. A writer holds the entry
// in this state only between its claim and the final store.
constexpr uint64_t kReservedW0 = 1ULL << 50;

extern std::vector<Entry> tt; // NOLINT
extern std::vector<Entry> tt_leaf; // NOLINT


// publishes a freshly claimed entry: w1 first, then the final w0 (both
// release). A reader that acquire-loads the final w0 is thereby guaranteed
// to see the matching w1 - entries can never be observed torn.
inline void PublishEntry(Entry& slot, uint64_t state_lo, uint64_t state_hi, uint8_t depth) {
    std::atomic_ref<uint64_t>(slot.w1).store(state_hi, std::memory_order_relaxed);
    std::atomic_ref<uint64_t>(slot.w0).store(state_lo | (uint64_t(depth) << 56),
                                             std::memory_order_release);
}


// claims an EMPTY entry with an atomic compare-and-swap: exactly one writer
// can win the EMPTY->RESERVED transition, all others see the entry as
// occupied. Returns true when the caller now owns the entry (and must
// publish it); false when the claim raced (the entry must be re-read).
inline bool ClaimEntry(Entry& slot) {
    std::atomic_ref<uint64_t> w0(slot.w0);
    uint64_t cur = kDefaultTTEntry.w0;
    return w0.compare_exchange_strong(cur, kReservedW0, std::memory_order_acq_rel);
}


void Init();
void Clear(size_t thread_idx, size_t num_threads);
InTT Contains(const State& state, const uint8_t& depth);


// returns true if the state is already in the TT with the current or lower depth
template<bool overwrite_existing_entries=false>
inline bool Insert(const State& state, const uint8_t& depth) {
    const uint64_t state_lo = PackStateLow(state);
    const uint64_t state_hi = PackStateHigh(state);
    Entry& slot = tt[StateHash1(state_lo, state_hi) % tt.size()];
    std::atomic_ref<uint64_t> w0(slot.w0);

    while (true) {
        uint64_t tt_w0 = w0.load(std::memory_order_acquire);
        if (tt_w0 == kDefaultTTEntry.w0) { // no entry in TT
            if (ClaimEntry(slot)) {
                PublishEntry(slot, state_lo, state_hi, depth);
                return false;
            }
            continue; // the claim raced - re-read the entry
        }
        if (tt_w0 == kReservedW0) { // a claim in flight
            return false;
        }
        const uint64_t tt_w1 = std::atomic_ref<uint64_t>(slot.w1).load(std::memory_order_relaxed);
        if ((tt_w0 & kStateMask) != state_lo || tt_w1 != state_hi) { // other entry in TT
            if constexpr (overwrite_existing_entries) {
                if (w0.compare_exchange_strong(tt_w0, kReservedW0, std::memory_order_acq_rel)) {
                    PublishEntry(slot, state_lo, state_hi, depth);
                }
            }
            return false;
        }
        if (uint8_t(tt_w0 >> 56) > depth) { // position with higher depth: improve it
            w0.compare_exchange_strong(tt_w0, state_lo | (uint64_t(depth) << 56),
                                       std::memory_order_acq_rel);
            return false; // was not present at <= depth
        }
        return true;
    }
}


// returns true if the state is already in the TT with the current or higher depth
inline bool InsertLeaf(const State& state, const uint8_t& depth) {
    const uint64_t state_lo = PackStateLow(state);
    const uint64_t state_hi = PackStateHigh(state);
    Entry& slot = tt_leaf[StateHash1(state_lo, state_hi) % tt_leaf.size()];
    std::atomic_ref<uint64_t> w0(slot.w0);

    while (true) {
        uint64_t tt_w0 = w0.load(std::memory_order_acquire);
        if (tt_w0 == kDefaultTTEntry.w0) { // no entry in TT
            if (ClaimEntry(slot)) {
                PublishEntry(slot, state_lo, state_hi, depth);
                return false;
            }
            continue; // the claim raced - re-read the entry
        }
        if (tt_w0 == kReservedW0) { // a claim in flight
            return false;
        }
        const uint64_t tt_w1 = std::atomic_ref<uint64_t>(slot.w1).load(std::memory_order_relaxed);
        if ((tt_w0 & kStateMask) != state_lo || tt_w1 != state_hi) { // other entry in TT
            return false;
        }
        if (uint8_t(tt_w0 >> 56) < depth) { // position with lower depth: improve it
            w0.compare_exchange_strong(tt_w0, state_lo | (uint64_t(depth) << 56),
                                       std::memory_order_acq_rel);
            return false; // was not present at >= depth
        }
        return true;
    }
}
}
