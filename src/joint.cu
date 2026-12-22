#include <vector>

#include "corner.hpp"
#include "cuda_memory_transfer.cuh"
#include "joint.hpp"
#include "rotation.hpp"

namespace joint{
extern std::vector<uint32_t> corner_change;
extern std::vector<uint32_t> row_index;
extern std::vector<std::array<uint32_t, corner::kNumSym>> slot_image_flag;
extern std::vector<std::array<uint32_t, kRowWords>> heuristic;
extern std::vector<std::array<std::array<uint16_t, kPairCfg>, kNumProbes>> edge_change;
extern std::vector<std::array<std::array<uint16_t, kPairCfg>, kNumProbes>> edge_rel;
extern std::vector<std::array<uint8_t, 32>> sym_change;
extern std::vector<std::array<uint8_t, 18>> rot_change;

__constant__ uint32_t* d_corner_change = nullptr;
__constant__ uint32_t* d_row_index = nullptr;
__constant__ uint32_t* d_slot_image_flag = nullptr;
__constant__ uint32_t* d_heuristic = nullptr;
__constant__ uint16_t* d_edge_change = nullptr;
__constant__ uint16_t* d_edge_rel = nullptr;
__constant__ uint8_t* d_sym_change = nullptr;
__constant__ uint8_t* d_rot_change = nullptr;

// the demo rotation order tables for runtime indexing on the device (same
// values as the constexpr C arrays in joint.hpp)
__constant__ uint8_t kDRotNewToStd[18] = {
    0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 13, 14, 15, 16, 17,
};
__constant__ uint8_t kDRotStdToNew[18] = {
    0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 13, 14, 15, 16, 17,
};


void UploadPrecomputationToDevice() {
    for (int i = 0; i < Settings::GetDeviceCount(); i++) {
        // upload it to the correct device
        cudaSetDevice(i);

        // joint heuristic precomputation
        UploadToDeviceSymbol(corner_change, d_corner_change);
        UploadToDeviceSymbol(row_index, d_row_index);
        UploadToDeviceSymbol(slot_image_flag, d_slot_image_flag);
        UploadToDeviceSymbol(heuristic, d_heuristic);
        UploadToDeviceSymbol(edge_change, d_edge_change);
        UploadToDeviceSymbol(edge_rel, d_edge_rel);
        UploadToDeviceSymbol(sym_change, d_sym_change);
        UploadToDeviceSymbol(rot_change, d_rot_change);
    }
}
}
