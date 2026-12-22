#include <vector>

#include "cuda_memory_transfer.cuh"
#include "tablebase.hpp"
#include "settings.hpp"

namespace tablebase {

__constant__ TBEntry* d_tablebase = nullptr;
__constant__ uint64_t d_tablebase_size;


void UploadPrecomputationToDevice() {
    for (int i = 0; i < Settings::GetDeviceCount(); i++) {
        // upload it to the correct device
        cudaSetDevice(i);

        // tablebase precomputation (the packed 16-byte entries, flat)
        UploadToDeviceSymbol(tablebase_depths.back(), d_tablebase);
        MemcpyToSymbol(tablebase_depths.back().size()/2, d_tablebase_size);
    }
}
}
