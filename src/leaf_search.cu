#include <cuda.h>
#include <cuda/std/bit>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cub/cub.cuh>
#include <cassert>
#include <cstdint>
#include <nvtx3/nvtx3.hpp>
#include <queue>
#include <vector>

#include "corner.cuh"
#include "corner.hpp"
#include "cuda_memory_transfer.cuh"
#include "cube.hpp"
#include "duplicate_rotations.hpp"
#include "duplicate_rotations.cuh"
#include "edge.cuh"
#include "edge.hpp"
#include "joint.cuh"
#include "joint.hpp"
#include "logger.hpp"
#include "rotation.hpp"
#include "leaf_search_rotations.cuh"
#include "settings.hpp"
#include "leaf_search_bridge.hpp"
#include "tablebase.cuh"
#include "transposition_table.hpp"


constexpr RegRotations kDefaultRegRotations = RegRotations();


struct DeviceSolution {
    int flag = int(false);
    State state = kNonLegalState;
    RegRotations reg_rotations = kDefaultRegRotations;
};


constexpr DeviceSolution kDefaultDeviceSolution = DeviceSolution();


__constant__ uint32_t num_gpu_threads;
__constant__ uint8_t cur_depth;
__constant__ uint8_t tb_depth;
__constant__ uint64_t duplicate_rotations_constmem[kDuplicateRotationDataSize];


__device__ inline void DRevRotation(uint8_t& rotation) {
    if (rotation % 2 == 0) {
        rotation += 1;
    }
    else {
        rotation -= 1;
    }
}


__global__ void DeviceLeafSearch (const uint8_t* d_starting_depths,
                                   State* d_states,
                                   joint::Frame* d_frames,
                                   RegRotations* d_reg_rotations,
                                   DeviceSolution* d_device_solution,
                                   uint64_t* d_num_position_threads) {
    // get current leaf thread idx
    uint32_t index = threadIdx.x + (blockIdx.x * blockDim.x);
    if (index >= num_gpu_threads) {
        return;
    }

    __shared__ uint64_t duplicate_rotations_sharedmem[kDuplicateRotationDataSize];
    if (threadIdx.x == 0) {
        for (int i = 0; i < kDuplicateRotationDataSize; i++) {
            duplicate_rotations_sharedmem[i] = duplicate_rotations_constmem[i];
        }
    }

    // load all global memory to registers
    // all accesses are coalesced

    // state
    State state = d_states[index];
    if (state.edge_pos == (uint32_t)-1) {
        return;
    }

    // the joint heuristic frame (a pure function of the state - two paths
    // reaching the same state have the same frame, so it survives the
    // save/restore between kernel launches)
    joint::Frame frame = d_frames[index];

    // general information
    uint16_t num_position_thread = 0;

    uint8_t starting_depth = d_starting_depths[index];

    // rotations
    RegRotations reg_rotations = d_reg_rotations[index];

    // make a constant number of positions during each kernel function call
    constexpr int kNumPosBatchSize = 200;
    for (int cur_pos_batch = 0; cur_pos_batch < kNumPosBatchSize; cur_pos_batch++) {
        // the goal is to search further in the dfs (from the leaf position) and stop if an improvement to the best_depth is not possible any more
        // for each loop cycle it will look at a new position or undo the move it has done during the dfs
        // the search is structured in a way that the current moment of the search can be saved to global memory and the kernel stops
        // at the next kernel start the search will continue from the previous search
        // this cube is now during a search phase with the starting position of leaf_thread_idx
        // the state is the current position of the search after all rotations from the leaf starting position

        // not possible with the current tablebase: every state within
        // tb_depth of solved is in the tablebase (and would have completed
        // the search directly), so a state that did not complete needs at
        // least tb_depth+1 more moves for any solution
        if (tb_depth+1 + reg_rotations.idx + starting_depth >= cur_depth) {
            EntriesSet(reg_rotations, uint8_t(kNumRot));
        }

        // the work split boundary of this thread
        const uint8_t cursor = EntriesAt(reg_rotations);
        if (reg_rotations.idx < reg_rotations.finish_idx ||
            (reg_rotations.idx == reg_rotations.finish_idx && cursor >= reg_rotations.finish_entry)) {
            break;
        }

        // no rotation left at this level -> undo the rotation done one level below
        // (the frame is recovered backwards: the parent's exact values from
        // the child's and the residue at the restored parent state)
        if (cursor >= kNumRot) {
            // the whole dfs is finished
            if (reg_rotations.idx == 0) {
                break;
            }
            EntriesSet(reg_rotations, 0);
            reg_rotations.idx--;
            uint8_t back_rotation = RotationsAt(reg_rotations)-1;
            DRevRotation(back_rotation);
            corner::DRotate(state.corner_slot, state.corner_sym, back_rotation);
            edge::DRotate(state.edge_pos, state.edge_sym, state.edge_orient, back_rotation);
            joint::DFrameRevert(frame, frame, joint::kDRotStdToNew[back_rotation],
                                state.corner_slot, state.corner_sym);
            continue;
        }

        // the next child through the joint module's row (the legal rotations
        // only, S' last): the entry provides the corner successor and the
        // real rotation, the frame the joint heuristic
        const uint32_t row_base = joint::d_row_index[state.corner_slot];
        const joint::DRowEntry entry = joint::DRowDecode(row_base, state.corner_sym, cursor);
        EntriesSet(reg_rotations, entry.conj == kNumRot-1 ? kNumRot : uint8_t(cursor + 1));
        const uint8_t rotation = entry.std_rot;

        if (reg_rotations.idx > 0) {
            if (IsDuplicateRotation(RotationsAtPrev(reg_rotations)-1, rotation, duplicate_rotations_sharedmem)) {
                continue;
            }
        }

        // only edge rotation
        uint32_t prev_edge_pos = state.edge_pos;
        uint16_t prev_edge_orient = state.edge_orient;
        uint8_t prev_edge_sym = state.edge_sym;
        uint32_t prev_corner_slot = state.corner_slot;
        uint8_t prev_corner_sym = state.corner_sym;
        edge::DRotate(state.edge_pos, state.edge_sym, state.edge_orient, rotation);
        state.corner_slot = entry.slot;
        state.corner_sym = entry.sym;

        // the joint heuristic of the child (recovered from this node's frame)
        joint::Frame child_frame;
        joint::DFrameUpdate(frame, child_frame, entry.demo_rot, entry.slot, entry.sym);
        uint8_t max_heuristic = 0;
        #pragma unroll
        for (int j = 0; j < joint::kNumProbes; j++) {
            max_heuristic = max(max_heuristic, child_frame.value[j]);
        }
        num_position_thread++;

        if (max_heuristic + reg_rotations.idx + 1 + starting_depth >= cur_depth) {
            // not possible to solve the next state with the current depth
            state.edge_pos = prev_edge_pos;
            state.edge_orient = prev_edge_orient;
            state.edge_sym = prev_edge_sym;
            state.corner_slot = prev_corner_slot;
            state.corner_sym = prev_corner_sym;
            continue;
        }

        RotationsSet(reg_rotations, rotation+1);
        reg_rotations.idx++;
        EntriesSet(reg_rotations, 0);
        frame = child_frame;

        // in tablebase -> found a solution
        if (max_heuristic <= tb_depth && tablebase::DContains(state)) {
            bool cur_found_solution = bool(atomicCAS(&d_device_solution->flag, int(false), int(true)));
            if (!cur_found_solution) { // first solution
                d_device_solution->reg_rotations = reg_rotations;
                d_device_solution->state = state;
            }
            break;
        }
    }

    // accumulate positions
    d_num_position_threads[index] += num_position_thread;

    // rotations
    d_reg_rotations[index] = reg_rotations;

    // state
    d_states[index] = state;
    d_frames[index] = frame;
}


__global__ void GetNewStates(SearchNode* d_position_queue, const int32_t* d_pos_queue_idx, const int32_t* d_pos_queue_num_elements, int32_t* atomic_offset_idx,
                             int32_t* d_free_splitmix_idx,
                             bool* d_possible_splitmix_idx,
                             uint8_t* d_starting_depths,
                             State* d_states,
                             joint::Frame* d_frames,
                             RegRotations* d_reg_rotations) {
    uint32_t index = threadIdx.x + (blockIdx.x * blockDim.x);
    if (index >= num_gpu_threads) {
        return;
    }

    // still has stuff to do
    RegRotations reg_rotations = d_reg_rotations[index];
    if (d_states[index].edge_pos != (uint32_t)-1) {
        const uint8_t cursor = EntriesAt(reg_rotations);
        if (reg_rotations.idx > reg_rotations.finish_idx ||
                (reg_rotations.idx == reg_rotations.finish_idx && cursor < reg_rotations.finish_entry)) {
            d_possible_splitmix_idx[index] = true;
            return;
        }
    }

    // index calculation
    d_possible_splitmix_idx[index] = false;
    int32_t current_offset_idx = atomicAdd(atomic_offset_idx, 1);

    // this thread has nothing to do anymore
    if (current_offset_idx >= *d_pos_queue_num_elements) {
        d_free_splitmix_idx[current_offset_idx - *d_pos_queue_num_elements] = index;
        return;
    }

    // add new position
    reg_rotations.d1 = 0;
    reg_rotations.d2 = 0;
    reg_rotations.e1 = 0;
    reg_rotations.e2 = 0;
    reg_rotations.idx = 0;
    reg_rotations.finish_idx = 0;
    reg_rotations.finish_entry = kNumRot;
    d_reg_rotations[index] = reg_rotations;
    int32_t pos_queue_idx = (*d_pos_queue_idx + current_offset_idx) % num_gpu_threads;
    SearchNode reg_node = d_position_queue[pos_queue_idx];
    d_states[index] = reg_node.state;
    d_frames[index] = reg_node.frame;
    d_starting_depths[index] = reg_node.depth;
}


__global__ void PostGetNewStates (int32_t* d_pos_queue_idx, int32_t* d_pos_queue_num_elements, int32_t* d_atomic_offset_idx, int32_t* d_num_reg_states, int32_t* d_atomic_splitmix) {
    uint32_t index = threadIdx.x + (blockIdx.x * blockDim.x);
    if (index == 0) {
        //                   already existing positions              newly added positions
        *d_num_reg_states = (num_gpu_threads - *d_atomic_offset_idx) + min(*d_atomic_offset_idx, *d_pos_queue_num_elements);
        *d_atomic_offset_idx = min(*d_atomic_offset_idx, *d_pos_queue_num_elements);
        *d_pos_queue_num_elements -= *d_atomic_offset_idx;
        *d_pos_queue_idx = (*d_pos_queue_idx + *d_atomic_offset_idx) % num_gpu_threads;
        *d_atomic_offset_idx = 0;
        *d_atomic_splitmix = 0;
    }
}


__global__ void SplitMixStates (RegRotations* d_reg_rotations, State* d_state, joint::Frame* d_frames, uint8_t* d_starting_depths, bool* d_possible_splitmix_idx, int32_t* d_free_splitmix_idx, int32_t* d_num_reg_states, int32_t* d_atomic_splitmix) {
    uint32_t index = threadIdx.x + (blockIdx.x * blockDim.x);
    if (index >= num_gpu_threads) {
        return;
    }
    if (num_gpu_threads - *d_num_reg_states == 0) {
        return;
    }
    if (!d_possible_splitmix_idx[index]) {
        return;
    }
    State state_start = d_state[index];
    if (state_start.edge_pos == (uint32_t)-1) {
        return;
    }
    joint::Frame frame_start = d_frames[index];

    RegRotations reg_rotations = d_reg_rotations[index];
    // don't split if the current position is at the moment during rotations
    if (reg_rotations.idx <= reg_rotations.finish_idx + 1) {
        return;
    }

    uint8_t starting_depth = d_starting_depths[index];

    // get to the position where you should split (the frame is recovered
    // backwards alongside the state)
    while (true) {
        EntriesSet(reg_rotations, 0);
        reg_rotations.idx--;
        // stop earlier if going inside is already finished
        if (reg_rotations.idx <= reg_rotations.finish_idx && EntriesAt(reg_rotations) >= reg_rotations.finish_entry) {
            d_reg_rotations[index].finish_idx++;
            d_reg_rotations[index].finish_entry = kNumRot;
            return;
        }
        // reverse rotation
        uint8_t cur_rotation = RotationsAt(reg_rotations)-1;
        DRevRotation(cur_rotation);
        corner::DRotate(state_start.corner_slot, state_start.corner_sym, cur_rotation);
        edge::DRotate(state_start.edge_pos, state_start.edge_sym, state_start.edge_orient, cur_rotation);
        joint::DFrameRevert(frame_start, frame_start, joint::kDRotStdToNew[cur_rotation],
                            state_start.corner_slot, state_start.corner_sym);

        if (reg_rotations.idx <= reg_rotations.finish_idx) {
            break;
        }
    }

    // the remaining row entries at the split level
    const uint32_t row_base = joint::d_row_index[state_start.corner_slot];
    uint32_t num_entries_left = 0;
    for (uint32_t k = EntriesAt(reg_rotations); k < kNumRot; k++) {
        const joint::DRowEntry e = joint::DRowDecode(row_base, state_start.corner_sym, k);
        num_entries_left++;
        if (e.conj == kNumRot-1) {
            break;
        }
    }

    // atomic check
    uint32_t atomic_splitmix = atomicAdd(d_atomic_splitmix, num_entries_left);
    if (*d_num_reg_states + atomic_splitmix + num_entries_left > num_gpu_threads) {
        return;
    }

    // increase for standard value
    d_reg_rotations[index].finish_idx++;
    d_reg_rotations[index].finish_entry = kNumRot;

    // do the splitmix: every remaining row entry at the split level becomes
    // the subtree of one idle thread
    for (uint32_t k = EntriesAt(reg_rotations); k < kNumRot; k++) {
        const joint::DRowEntry e = joint::DRowDecode(row_base, state_start.corner_sym, k);
        int32_t splitmix_idx = d_free_splitmix_idx[atomic_splitmix++];
        RotationsSet(reg_rotations, uint8_t(e.std_rot+1));
        EntriesSet(reg_rotations, uint8_t(k));
        reg_rotations.finish_idx = reg_rotations.idx;
        reg_rotations.finish_entry = uint8_t(k+1);
        d_reg_rotations[splitmix_idx] = reg_rotations;
        d_state[splitmix_idx] = state_start;
        d_frames[splitmix_idx] = frame_start;
        d_starting_depths[splitmix_idx] = starting_depth;
        if (e.conj == kNumRot-1) {
            break;
        }
    }
}


// device memory only
__global__ void MemInitialization(RegRotations* d_reg_rotations, State* d_state, joint::Frame* d_frames, uint8_t* d_starting_depths,
        DeviceSolution* d_device_solution, uint64_t* d_num_position_threads, int32_t* d_atomic_offset_idx,
        int32_t* d_num_reg_states, int32_t* d_free_splitmix_idx,
        bool* d_possible_splitmix_idx, int32_t* d_atomic_splitmix,
        int32_t* d_pos_queue_idx, int32_t* d_pos_queue_num_elements,
        SearchNode* d_position_queue) {
    // get current leaf thread idx
    uint32_t index = threadIdx.x + (blockIdx.x * blockDim.x);
    if (index >= num_gpu_threads) {
        return;
    }

    if (index == 0) {
        *d_device_solution = kDefaultDeviceSolution;
        *d_atomic_offset_idx = 0;
        *d_num_reg_states = 0;
        *d_atomic_splitmix = 0;
        *d_pos_queue_idx = 0;
        *d_pos_queue_num_elements = 0;
    }

    d_reg_rotations[index] = kDefaultRegRotations;
    d_state[index] = kNonLegalState;
    d_frames[index] = joint::Frame{};
    d_starting_depths[index] = -1;
    d_num_position_threads[index] = 0;
    d_free_splitmix_idx[index] = 0;
    d_possible_splitmix_idx[index] = false;
    d_position_queue[index] = SearchNode{kNonLegalState, joint::Frame{}, uint8_t(-1)};
}


void CudaConstMemInitialize () {
    for (int i = 0; i < Settings::GetDeviceCount(); i++) {
        // upload it to the correct device
        cudaSetDevice(i);
        MemcpyToSymbol(uint32_t(Settings::GetNumGPUThreads()), num_gpu_threads);
        MemcpyToSymbol(Settings::GetTBDepth(), tb_depth);
        MemcpyToSymbol(DuplicateRotations::GetData(), duplicate_rotations_constmem);
    }
}


void CudaConstMemChangeCurDepth (uint8_t depth) {
    for (int i = 0; i < Settings::GetDeviceCount(); i++) {
        // upload it to the correct device
        cudaSetDevice(i);
        MemcpyToSymbol(depth, cur_depth);
    }
    cudaDeviceSynchronize();
}


void UploadBatchesToDevice (SharedLeafStates& shared_leaf_states,
        LocalBuffer& local_buffer, size_t& local_buffer_idx,
        std::vector<SearchNode>& position_queue,
        int32_t& pos_queue_idx, int32_t& pos_queue_num_elements,
        int32_t*& d_pos_queue_idx, int32_t*& d_pos_queue_num_elements,
        SearchNode* d_position_queue, const cudaStream_t& cuda_stream) {

    int new_num_elements = 0;
    while (pos_queue_num_elements + new_num_elements < Settings::GetNumGPUThreads()) {
        // get from shared
        if (local_buffer_idx >= local_buffer->size()) {
            std::lock_guard<std::mutex> lock(shared_leaf_states.mtx);
            if (shared_leaf_states.shared_ptrs.empty()) {
                break;
            }
            local_buffer = std::move(shared_leaf_states.shared_ptrs.front());
            local_buffer_idx = 0;
            shared_leaf_states.shared_ptrs.pop();
            shared_leaf_states.cv.notify_one();
        }

        // get num elements to copy
        int num_elements_local_buffer = local_buffer->size() - local_buffer_idx;
        int copy_num_elements = std::min(num_elements_local_buffer, Settings::GetNumGPUThreads() - pos_queue_num_elements - new_num_elements);
        if (((pos_queue_idx + pos_queue_num_elements + new_num_elements) % Settings::GetNumGPUThreads()) + copy_num_elements >= Settings::GetNumGPUThreads()) {
            copy_num_elements = Settings::GetNumGPUThreads() - ((pos_queue_idx + pos_queue_num_elements + new_num_elements) % Settings::GetNumGPUThreads());
        }

        // copy these elements to the host pos_queue
        assert(local_buffer_idx + copy_num_elements <= local_buffer->size());
        assert(pos_queue_num_elements + new_num_elements + copy_num_elements <= Settings::GetNumGPUThreads());
        assert(((pos_queue_idx + pos_queue_num_elements + new_num_elements) % Settings::GetNumGPUThreads()) + copy_num_elements <= Settings::GetNumGPUThreads());
        std::copy(local_buffer->begin()+local_buffer_idx,
                  local_buffer->begin()+local_buffer_idx+copy_num_elements,
                  position_queue.begin()+((pos_queue_idx + pos_queue_num_elements + new_num_elements) % Settings::GetNumGPUThreads()));

        new_num_elements += copy_num_elements;
        local_buffer_idx += copy_num_elements;
    }

    // copy to device wrap around
    if (((pos_queue_idx + pos_queue_num_elements) % Settings::GetNumGPUThreads()) + new_num_elements > Settings::GetNumGPUThreads()) {
        int copy_num_elements = Settings::GetNumGPUThreads() - ((pos_queue_idx + pos_queue_num_elements) % Settings::GetNumGPUThreads());
        cudaError_t err = cudaMemcpyAsync(d_position_queue + ((pos_queue_idx + pos_queue_num_elements) % Settings::GetNumGPUThreads()),
                        position_queue.data() + ((pos_queue_idx + pos_queue_num_elements) % Settings::GetNumGPUThreads()),
                        sizeof(SearchNode)*copy_num_elements, cudaMemcpyHostToDevice, cuda_stream);
        pos_queue_num_elements += copy_num_elements;
        new_num_elements -= copy_num_elements;
        if (err != cudaSuccess) {
            LOG_CRITICAL(cudaGetErrorString(err));
        }
    }

    // copy to device wrap around
    int copy_num_elements = new_num_elements;
    cudaError_t err = cudaMemcpyAsync(d_position_queue + ((pos_queue_idx + pos_queue_num_elements) % Settings::GetNumGPUThreads()),
                    position_queue.data() + ((pos_queue_idx + pos_queue_num_elements) % Settings::GetNumGPUThreads()),
                    sizeof(SearchNode)*copy_num_elements, cudaMemcpyHostToDevice, cuda_stream);
    pos_queue_num_elements += copy_num_elements;
    new_num_elements -= copy_num_elements;
    if (err != cudaSuccess) {
        LOG_CRITICAL(cudaGetErrorString(err));
    }

    MemcpyToDeviceStream(pos_queue_idx, d_pos_queue_idx, cuda_stream);
    MemcpyToDeviceStream(pos_queue_num_elements, d_pos_queue_num_elements, cuda_stream);
}


void DeviceLeafManager (int gpu_idx, SharedSearch& shared_search, SharedLeafStates& shared_leaf_states, SharedLeafSolution& shared_leaf_solution,
        cudaStream_t& cuda_stream,
        size_t& grid_dim,
        RegRotations* d_reg_rotations,
        State* d_states,
        joint::Frame* d_frames,
        uint8_t* d_starting_depths,
        int32_t* d_atomic_offset_idx,
        int32_t* d_free_splitmix_idx,
        bool* d_possible_splitmix_idx,
        int32_t* d_atomic_splitmix,
        uint64_t* d_num_position_threads,
        DeviceSolution& device_solution,
        DeviceSolution* d_device_solution,
        int32_t& num_reg_states,
        int32_t* d_num_reg_states,
        int32_t& pos_queue_idx,
        int32_t* d_pos_queue_idx,
        int32_t& pos_queue_num_elements,
        int32_t* d_pos_queue_num_elements,
        std::vector<SearchNode>& position_queue,
        SearchNode* d_position_queue,
        uint64_t* d_total_num_position_threads,
        void* d_temp,
        size_t& num_temp_bytes) {
    while (true) {
        shared_search.start_work->arrive_and_wait();
        // stopping of the program
        if (shared_search.finished.load()) {
            break;
        }

        // get data from main thread
        uint8_t solution_depth = shared_leaf_states.depth;
        MemcpyToSymbolStream(solution_depth, cur_depth, cuda_stream);
        int scramble_idx = shared_leaf_states.scramble_idx;
        if (gpu_idx == 0) {
            nvtxMark(("Cube " + std::to_string(scramble_idx) + " depth " + std::to_string(solution_depth)).c_str());
        }

        // resetting everything
        MemInitialization<<<grid_dim, kBlockDim, 0, cuda_stream>>>(d_reg_rotations, d_states, d_frames, d_starting_depths, d_device_solution, d_num_position_threads, d_atomic_offset_idx, d_num_reg_states, d_free_splitmix_idx, d_possible_splitmix_idx, d_atomic_splitmix, d_pos_queue_idx, d_pos_queue_num_elements, d_position_queue);
        num_reg_states = 0;
        pos_queue_idx = 0;
        pos_queue_num_elements = 0;
        device_solution = DeviceSolution();
        std::fill(position_queue.begin(), position_queue.end(), SearchNode{kNonLegalState, joint::Frame{}, uint8_t(-1)});

        // local buffer
        LocalBuffer local_buffer = std::make_shared<std::vector<SearchNode>>();;
        size_t local_buffer_idx = 0;

        while (local_buffer_idx != local_buffer->size() || pos_queue_num_elements != 0 || !shared_leaf_states.finished_depth.load() || num_reg_states != 0) {
            GetNewStates<<<grid_dim, kBlockDim, 0, cuda_stream>>>(d_position_queue, d_pos_queue_idx, d_pos_queue_num_elements, d_atomic_offset_idx, d_free_splitmix_idx, d_possible_splitmix_idx, d_starting_depths, d_states, d_frames, d_reg_rotations);
            PostGetNewStates<<<1, 1, 0, cuda_stream>>>(d_pos_queue_idx, d_pos_queue_num_elements, d_atomic_offset_idx, d_num_reg_states, d_atomic_splitmix);
            SplitMixStates<<<grid_dim, kBlockDim, 0, cuda_stream>>>(d_reg_rotations, d_states, d_frames, d_starting_depths, d_possible_splitmix_idx, d_free_splitmix_idx, d_num_reg_states, d_atomic_splitmix);
            MemcpyFromDeviceStream(pos_queue_idx, d_pos_queue_idx, cuda_stream);
            MemcpyFromDeviceStream(pos_queue_num_elements, d_pos_queue_num_elements, cuda_stream);
            MemcpyFromDeviceStream(device_solution, d_device_solution, cuda_stream);
            MemcpyFromDeviceStream(num_reg_states, d_num_reg_states, cuda_stream);
            cudaStreamSynchronize(cuda_stream);
            DeviceLeafSearch<<<grid_dim, kBlockDim, 0, cuda_stream>>>(d_starting_depths, d_states, d_frames, d_reg_rotations, d_device_solution, d_num_position_threads);
            UploadBatchesToDevice(shared_leaf_states, local_buffer, local_buffer_idx, position_queue, pos_queue_idx, pos_queue_num_elements, d_pos_queue_idx, d_pos_queue_num_elements, d_position_queue, cuda_stream);
            if (shared_leaf_solution.finished.load(std::memory_order_acquire)) {
                break;
            }
            if (bool(device_solution.flag)) {
                break;
            }
        }
        MemcpyFromDeviceStream(device_solution, d_device_solution, cuda_stream);
        cudaStreamSynchronize(cuda_stream);
        if (bool(device_solution.flag)) {
            bool winner = false;
            {
                std::lock_guard<std::mutex> lock(shared_leaf_states.mtx);
                if (!shared_leaf_solution.finished.load(std::memory_order_relaxed)) {
                    shared_leaf_solution.state = device_solution.state;
                    shared_leaf_solution.finished.store(true, std::memory_order_release);
                    shared_leaf_states.cv.notify_all();
                    winner = true;
                }
            }
            if (winner) {
                State state = device_solution.state;
                RegRotations reg_rotations = device_solution.reg_rotations;
                while (true) {
                    transposition_table::Insert<true>(state, 2*(solution_depth-Settings::GetTBDepth()-1));
                    reg_rotations.idx--;
                    solution_depth--;
                    if (reg_rotations.idx == -1) {
                        break;
                    }
                    uint8_t rotation = GetRevRotation(RotationsAt(reg_rotations)-1);
                    corner::Rotate(state.corner_slot, state.corner_sym, rotation);
                    edge::Rotate(state.edge_pos, state.edge_sym, state.edge_orient, rotation);
                }
            }
        }

        // accumulate num_positions
        uint64_t total_num_position_threads = 0;
        cub::DeviceReduce::Sum(d_temp, num_temp_bytes, d_num_position_threads, d_total_num_position_threads, Settings::GetNumGPUThreads(), cuda_stream);
        MemcpyFromDeviceStream(total_num_position_threads, d_total_num_position_threads, cuda_stream);
        cudaStreamSynchronize(cuda_stream);
        shared_search.leaf_cnt.fetch_add(total_num_position_threads);

        // finished
        shared_search.done_work->arrive_and_wait();
    }
}


void DeviceLeafManagerInit (int gpu_idx, SharedSearch& shared_search,
        SharedLeafStates& shared_leaf_states, SharedLeafSolution& shared_leaf_solution) {
    // set the device for this thread
    cudaError_t err = cudaSetDevice(gpu_idx);
    if (err != cudaSuccess) {
        LOG_CRITICAL(cudaGetErrorString(err));
    }

    size_t grid_dim = ((Settings::GetNumGPUThreads()-1)/kBlockDim)+1;

    // create stream
    cudaStream_t cuda_stream;
    cudaStreamCreate(&cuda_stream);

    // device memory only
    RegRotations* d_reg_rotations;
    MallocOnDeviceStream(d_reg_rotations, Settings::GetNumGPUThreads(), cuda_stream);
    State* d_states;
    MallocOnDeviceStream(d_states, Settings::GetNumGPUThreads(), cuda_stream);
    joint::Frame* d_frames;
    MallocOnDeviceStream(d_frames, Settings::GetNumGPUThreads(), cuda_stream);
    uint8_t* d_starting_depths;
    MallocOnDeviceStream(d_starting_depths, Settings::GetNumGPUThreads(), cuda_stream);
    int32_t* d_atomic_offset_idx;
    MallocOnDeviceStream(d_atomic_offset_idx, 1, cuda_stream);
    int32_t* d_free_splitmix_idx;
    MallocOnDeviceStream(d_free_splitmix_idx, Settings::GetNumGPUThreads(), cuda_stream);
    bool* d_possible_splitmix_idx;
    MallocOnDeviceStream(d_possible_splitmix_idx, Settings::GetNumGPUThreads(), cuda_stream);
    int32_t* d_atomic_splitmix;
    MallocOnDeviceStream(d_atomic_splitmix, 1, cuda_stream);

    // copied at the end of the leaf manager
    uint64_t* d_num_position_threads;
    MallocOnDeviceStream(d_num_position_threads, Settings::GetNumGPUThreads(), cuda_stream);

    // copied after every kernel
    DeviceSolution device_solution;
    DeviceSolution* d_device_solution;
    MallocOnDeviceStream(d_device_solution, 1, cuda_stream);
    HostRegister(device_solution);
    int32_t num_reg_states;
    int32_t* d_num_reg_states;
    MallocOnDeviceStream(d_num_reg_states, 1, cuda_stream);
    HostRegister(num_reg_states);

    // circular queue with Settings::GetNumGPUThreads elements
    int32_t pos_queue_idx;
    int32_t* d_pos_queue_idx;
    int32_t pos_queue_num_elements;
    int32_t* d_pos_queue_num_elements;
    std::vector<SearchNode> position_queue(Settings::GetNumGPUThreads());
    SearchNode* d_position_queue;
    MallocOnDeviceStream(d_position_queue, Settings::GetNumGPUThreads(), cuda_stream);
    HostRegister(position_queue);
    HostRegister(pos_queue_idx);
    HostRegister(pos_queue_num_elements);
    MallocOnDeviceStream(d_pos_queue_idx, 1, cuda_stream);
    MallocOnDeviceStream(d_pos_queue_num_elements, 1, cuda_stream);

    uint64_t* d_total_num_position_threads;
    MallocOnDeviceStream(d_total_num_position_threads, 1, cuda_stream);
    void* d_temp = nullptr;
    size_t num_temp_bytes = 0;
    cub::DeviceReduce::Sum(d_temp, num_temp_bytes, d_num_position_threads, d_total_num_position_threads, Settings::GetNumGPUThreads(), cuda_stream);
    err = cudaMallocAsync(&d_temp, num_temp_bytes, cuda_stream);
    if (err != cudaSuccess) {
        LOG_CRITICAL(cudaGetErrorString(err));
    }

    DeviceLeafManager(gpu_idx, shared_search, shared_leaf_states, shared_leaf_solution, cuda_stream, grid_dim, d_reg_rotations, d_states,
            d_frames, d_starting_depths, d_atomic_offset_idx, d_free_splitmix_idx, d_possible_splitmix_idx, d_atomic_splitmix, d_num_position_threads,
            device_solution, d_device_solution, num_reg_states, d_num_reg_states, pos_queue_idx, d_pos_queue_idx, pos_queue_num_elements,
            d_pos_queue_num_elements, position_queue, d_position_queue, d_total_num_position_threads, d_temp, num_temp_bytes);

    FreeCudaPointerStream(d_temp, cuda_stream);

    cudaHostUnregister(&device_solution);
    cudaHostUnregister(&num_reg_states);
    cudaHostUnregister(position_queue.data());
    cudaHostUnregister(&pos_queue_idx);
    cudaHostUnregister(&pos_queue_num_elements);
    FreeCudaPointerStream(d_reg_rotations, cuda_stream);
    FreeCudaPointerStream(d_states, cuda_stream);
    FreeCudaPointerStream(d_frames, cuda_stream);
    FreeCudaPointerStream(d_starting_depths, cuda_stream);
    FreeCudaPointerStream(d_atomic_offset_idx, cuda_stream);
    FreeCudaPointerStream(d_free_splitmix_idx, cuda_stream);
    FreeCudaPointerStream(d_possible_splitmix_idx, cuda_stream);
    FreeCudaPointerStream(d_atomic_splitmix, cuda_stream);
    FreeCudaPointerStream(d_num_position_threads, cuda_stream);
    FreeCudaPointerStream(d_device_solution, cuda_stream);
    FreeCudaPointerStream(d_num_reg_states, cuda_stream);
    FreeCudaPointerStream(d_position_queue, cuda_stream);
    FreeCudaPointerStream(d_pos_queue_idx, cuda_stream);
    FreeCudaPointerStream(d_pos_queue_num_elements, cuda_stream);
    FreeCudaPointerStream(d_total_num_position_threads, cuda_stream);
    cudaStreamSynchronize(cuda_stream);
    cudaStreamDestroy(cuda_stream);
}
