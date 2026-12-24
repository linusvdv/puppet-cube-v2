#pragma once
#include <array>
#include <cstdint>
#include <vector>

#include "rotation.hpp"
#include "utils.hpp"


namespace corner {
constexpr int kNumCorners = 8;
constexpr uint16_t kNumPos = Factorial(kNumCorners); // 40320 (raw lehmer position space)
constexpr uint16_t kNumOrient = Power(3, 7);         // 2187 (raw orientation space)
constexpr int kNumSym = 6;                           // the corner symmetry group
constexpr uint32_t kNumSlots = 1922856;              // reachable (class, frame) pairs
constexpr uint32_t kExpectedReachable = 11382336;    // reachable raw corner states
constexpr uint8_t kMaxSymChanges = 32;               // 5 bits in slot_move
constexpr uint32_t kIllegalMove = 0xFFFFFFFFu;
constexpr uint32_t kSlotIdMask = (1u << 22) - 1;     // next slot id, low 22 bits
// the packed state low word (cube.hpp PackStateLow) gives the slot 21 bits
// (the witness sym rides at bit 21) - a tighter bound than slot_move's
// 22-bit field
static_assert(kNumSlots < (1u << 21), "corner slots must fit the 21-bit state packing");


// the module tables (the joint module and the device upload read them)
extern std::vector<std::array<uint32_t, kNumRot>> slot_move;  // [slot][std rot]
extern std::vector<std::array<uint32_t, kNumSym>> slot_image; // [slot][h]
extern std::vector<uint64_t> word;                            // [slot*kNumSym + sym]
extern std::vector<uint8_t> conj_rot;     // [sym*kNumRot + std rot]
extern std::vector<uint8_t> sym_change;   // [change*kNumSym + sym] = new sym | h << 3
extern uint8_t sym_change_cnt;


void Init();
uint64_t GetHeuristic(uint32_t slot, uint8_t sym);
// 3 lookups (device twin: DRotate in corner.cuh - mirror changes)
bool Rotate(uint32_t& slot, uint8_t& sym, uint8_t rot);
// raw (pos, orient) -> (slot << 3) | sym for the user input conversion;
// kIllegalMove if the raw corner state is not reachable (bandaged)
uint32_t RawToState(uint16_t pos, uint16_t orient);

// [slot*6 + sym] -> the encoding of sym^-1 . R_slot . sym: the identity on
// live combos, the reachable escape for the phantom combos. Generated with
// the module and saved to its own file (corner_conj_state.bin); the joint
// module's heuristic generation reads it (EnsureConjState) and frees it.
extern std::vector<uint32_t> conj_state;
void EnsureConjState();
}
