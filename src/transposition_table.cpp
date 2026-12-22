#include <algorithm>
#include <atomic>
#include <cstring>
#include <vector>
#include "cube.hpp"
#include "logger.hpp"
#include "settings.hpp"
#include "transposition_table.hpp"


namespace transposition_table {
std::vector<Entry> tt; // NOLINT
std::vector<Entry> tt_leaf; // NOLINT

// the default entry is 16 bytes of 0xFF, so the clear is a plain memset
// pattern (an std::fill over the struct is measurably slower than memset)
template<typename T>
inline void MemsetTT(T& target, size_t thread_idx, size_t num_threads) {
    uint8_t* data = reinterpret_cast<uint8_t*>(target.data());
    const uint64_t size = sizeof(Entry)*target.size();
    const uint64_t begin = (size*thread_idx)/num_threads;
    const uint64_t end = (size*(thread_idx+1))/num_threads;
    std::memset(data + begin, 0xFF, end - begin);
}

void Clear() {
    std::fill(tt.begin(), tt.end(), kDefaultTTEntry);
    std::fill(tt_leaf.begin(), tt_leaf.end(), kDefaultTTEntry);
}
void Clear(size_t thread_idx, size_t num_threads) {
    MemsetTT(tt, thread_idx, num_threads);
    MemsetTT(tt_leaf, thread_idx, num_threads);
}


void Init() {
    uint64_t num_elements = (uint64_t(Settings::GetTTSize())*1024*1024) / sizeof(Entry); // NOLINT
    constexpr uint64_t kMinTTSize = 1<<12;
    if (num_elements < kMinTTSize) { // This should never happen as it is < 64kB
        LOG_ERROR("Transposition Table too small");
        num_elements = kMinTTSize;
        LOG_WARNING("Set Transposition Table size to ", num_elements*sizeof(Entry) / 1024, "kB");
    }
    // construct with the default entry directly (a value initialized vector
    // would have to be written twice)
    std::vector<Entry>(num_elements, kDefaultTTEntry).swap(tt);
    std::vector<Entry>(num_elements, kDefaultTTEntry).swap(tt_leaf);
}


InTT Contains(const State& state, const uint8_t& depth) {
    const uint64_t state_lo = PackStateLow(state);
    const uint64_t state_hi = PackStateHigh(state);
    Entry& slot = tt[StateHash1(state_lo, state_hi) % tt.size()];

    const uint64_t tt_w0 = std::atomic_ref<uint64_t>(slot.w0).load(std::memory_order_acquire);
    if (tt_w0 == kDefaultTTEntry.w0) { // no entry in TT
        return InTT::kFalse;
    }
    if (tt_w0 == kReservedW0) { // a claim in flight
        return InTT::kCollision;
    }
    const uint64_t tt_w1 = std::atomic_ref<uint64_t>(slot.w1).load(std::memory_order_relaxed);
    if ((tt_w0 & kStateMask) != state_lo || tt_w1 != state_hi) { // other entry in TT
        return InTT::kCollision;
    }
    if (uint8_t(tt_w0 >> 56) > depth) { // position with higher depth
        return InTT::kHighDepth;
    }
    return InTT::kTrue;
}
}
