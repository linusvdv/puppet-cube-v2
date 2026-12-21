#include <vector>

#include "corner.hpp"
#include "cuda_memory_transfer.cuh"
#include "rotation.hpp"

namespace corner{
extern std::vector<std::array<uint32_t, kNumRot>> slot_move;
extern std::vector<std::array<uint32_t, kNumSym>> slot_image;
extern std::vector<uint64_t> word;
extern std::vector<uint8_t> conj_rot;
extern std::vector<uint8_t> sym_change;

__constant__ uint32_t* d_slot_move = nullptr;
__constant__ uint32_t* d_slot_image = nullptr;
__constant__ uint64_t* d_word = nullptr;
__constant__ uint8_t* d_conj_rot = nullptr;
__constant__ uint8_t* d_sym_change = nullptr;


void UploadPrecomputationToDevice() {
    for (int i = 0; i < Settings::GetDeviceCount(); i++) {
        // upload it to the correct device
        cudaSetDevice(i);

        // corner precomputation
        UploadToDeviceSymbol(slot_move, d_slot_move);
        UploadToDeviceSymbol(slot_image, d_slot_image);
        UploadToDeviceSymbol(word, d_word);
        UploadToDeviceSymbol(conj_rot, d_conj_rot);
        UploadToDeviceSymbol(sym_change, d_sym_change);
    }
}
}
