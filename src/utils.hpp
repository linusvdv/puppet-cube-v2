#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#ifdef __GLIBC__
#include <malloc.h>
#endif

#include "logger.hpp"
#include "settings.hpp"


using Vec3i = std::array<int, 3>;
using Mat3i = std::array<std::array<int, 3>, 3>;


// glibc raises its mmap threshold dynamically (up to 32 MB) whenever a
// large mapping is freed - after the precomputation frees its first big
// buffer, the medium sized per-thread buffers would land in per-thread
// arenas instead, and freed arena memory is never returned to the os. A
// fixed low threshold makes every larger allocation an own mapping:
// freed = returned. Call once per process, before the precomputation.
inline void FixAllocatorThreshold() {
#ifdef __GLIBC__
    mallopt(M_MMAP_THRESHOLD, 128*1024);
#endif
}


// web builds neither read nor write the precomputation files: the tables
// are generated into memory on every start (persisting them into the
// browser would double the memory through the virtual file system).
// set once before the precomputation (cli/gui keep the file caching)
inline bool no_file_io = false;

// optional progress hook of the precomputation stages (the web entry pipes
// the stage names into its event queue so the page can show them while the
// blocking initialization runs on a pthread)
inline std::function<void(const std::string&)> progress_hook = nullptr;


constexpr uint64_t Factorial(int n) {
    return n <= 1 ? 1 : n * Factorial(n-1);
}

template <typename T>
constexpr T Power(T base, unsigned int exp) {
    T result = 1;
    while (exp > 0) {
        if (exp & 1) {
            if (base != 0 && result > std::numeric_limits<T>::max() / base) {
                throw std::overflow_error("power: overflow");
            }
            result *= base;
        }
        if (exp > 1) { // avoid overflow on final squaring when we won't use it
            if (base != 0 && base > std::numeric_limits<T>::max() / base) {
                throw std::overflow_error("power: overflow");
            }
        }
        base *= base;
        exp >>= 1;
    }
    return result;
}


template <typename T>
inline void AtomicMin(std::atomic<T>& lhs, T rhs) {
    static_assert(std::is_integral_v<T>, "AtomicMin requires integral type");

    T old = lhs.load(std::memory_order_relaxed);

    while (old > rhs &&
           !lhs.compare_exchange_weak(
               old, rhs,
               std::memory_order_relaxed,
               std::memory_order_relaxed))
    {}
}


template<typename T, std::size_t N>
std::array<std::array<T, N>, N> MatMul(const std::array<std::array<T, N>, N>& lhs,
                                         const std::array<std::array<T, N>, N>& rhs) {
    std::array<std::array<T, N>, N> res = {};
    for (std::size_t i = 0; i < N; i++) {
        for (std::size_t j = 0; j < N; j++) {
            for (std::size_t k = 0; k < N; k++) {
                res[i][j] += lhs[i][k] * rhs[k][j];
            }
        }
    }
    return res;
}


template<typename T, std::size_t N>
std::array<std::array<T, N>, N> MatTrans(const std::array<std::array<T, N>, N>& mat) {
    std::array<std::array<T, N>, N> res = {};
    for (std::size_t i = 0; i < N; i++) {
        for (std::size_t j = 0; j < N; j++) {
            res[i][j] = mat[j][i];
        }
    }
    return res;
}


template<typename T, std::size_t N>
std::array<T, N> MatVecMul(const std::array<std::array<T, N>, N>& mat,
                             const std::array<T, N>& vec) {
    std::array<T, N> res = {};
    for (std::size_t i = 0; i < N; i++) {
        for (std::size_t j = 0; j < N; j++) {
            res[i] += mat[i][j] * vec[j];
        }
    }
    return res;
}


// place where the precomputation is stored
inline std::string GetFilePath (std::string file_name) {
    // path/to/puppet-cube-v2/precomputation/file_name
    return Settings::GetRootPath() + "precomputation/" + file_name;
}


// runs fn over [0, items) in fixed-size chunks on a thread pool. For the
// order-independent build steps of the precomputation generation (the
// output must never depend on the chunking). Uses every hardware thread
// regardless of -t: the generation is a one-time cost and the searches
// only start after it finishes.
template <class F>
inline void ParallelFor(uint64_t items, uint64_t chunk, F&& fn) {
    const uint64_t num_chunks = (items + chunk - 1) / chunk;
    const int threads = std::max(1, int(std::thread::hardware_concurrency()));
    const int t = int(std::min<uint64_t>(threads, num_chunks));
    std::atomic<uint64_t> next{0};
    std::vector<std::jthread> pool;
    for (int i = 0; i < t; i++) {
        pool.emplace_back([&] {
            for (;;) {
                const uint64_t c = next.fetch_add(1, std::memory_order_relaxed);
                if (c >= num_chunks) {
                    return;
                }
                fn(c * chunk, std::min(items, c * chunk + chunk));
            }
        });
    }
    pool.clear();
}


// writes a precomputation file through a temp file + rename, so a failed
// or interrupted write can never leave a partial file behind (a partial
// file would be unreadable at the next start). The temp file sits in the
// same directory, so the rename stays on one filesystem.
template<typename WriteFn>
inline void SaveFileAtomic(const std::string& tag, const std::string& path, WriteFn&& write_fn) {
    const std::string tmp_path = path + ".tmp";
    bool ok = false;
    if (std::FILE* write_file = std::fopen(tmp_path.c_str(), "wb")) {
        ok = write_fn(write_file);
        if (std::fclose(write_file) != 0) {
            ok = false;  // the buffered data is only flushed on close
        }
    }
    if (ok && std::rename(tmp_path.c_str(), path.c_str()) == 0) {
        return;
    }
    std::remove(tmp_path.c_str());
    LOG_ERROR(tag, "not able to save precomputation to file", path);
}


// if there is no file storing the precomputation run the precomputation
template<typename T, typename Generator>
void LoadOrGenerate(const std::string& step_tag, Generator&& generate_func,
                    const std::string file_name, std::vector<T>& target, size_t expected_size) {
    if (progress_hook) {
        progress_hook(step_tag);
    }
    if (no_file_io) {
        LOG_ALL(step_tag, "precompute ...");
        generate_func();
        LOG_MEMORY();
        if (target.size() != expected_size) {
            LOG_CRITICAL(step_tag, "Wrong precomputation size:", target.size(), "/", expected_size);
        }
        return;
    }
    const std::string path = GetFilePath(file_name);
    if (std::FILE* read_file = std::fopen(path.c_str(), "rb")) {
        // read content of file
        target.resize(expected_size);
        const bool ok = std::fread(target.data(), sizeof(T), expected_size, read_file) == expected_size;
        std::fclose(read_file);
        if (ok) {
            LOG_ALL(step_tag, "read from file");
            LOG_MEMORY();
            return;
        }
        // a truncated file (e.g. the remains of a failed write) regenerates
        // instead of bricking the start
        LOG_WARNING(step_tag, "was not able to read file", path, "- regenerating");
    }
    // no file (or an unreadable one): do the precomputation
    LOG_ALL(step_tag, "precompute ...");
    generate_func();
    LOG_MEMORY();

    if (target.size() != expected_size) {
        LOG_CRITICAL(step_tag, "Wrong precomputation size:", target.size(), "/", expected_size);
    }

    SaveFileAtomic(step_tag, path, [&](std::FILE* write_file) {
        return std::fwrite(target.data(), sizeof(T), expected_size, write_file) == expected_size;
    });
}


// Load pass
inline bool TryLoadAll(const std::string& /*unused*/) {
    return true;
}

template<typename T, typename... Rest>
bool TryLoadAll(const std::string& tag,
                const std::string& file_name, std::vector<T>& target, size_t expected_size,
                Rest&&... rest) {
    const std::string path = GetFilePath(file_name);

    if (std::FILE* read_file = std::fopen(path.c_str(), "rb")) {
        target.resize(expected_size);
        const bool read_correctly = std::fread(target.data(), sizeof(T), expected_size, read_file) == expected_size;
        std::fclose(read_file);
        if (!read_correctly) {
            // a truncated file regenerates everything, like a missing one
            LOG_WARNING(tag, "was not able to read file", path, "- regenerating");
            return false;
        }
    } else {
        LOG_ALL(tag, file_name, "not found");
        return false;
    }

    return TryLoadAll(tag, std::forward<Rest>(rest)...);
}


// Save pass
inline void SaveAll(const std::string& /*unused*/) {}

template<typename T, typename... Rest>
void SaveAll(const std::string& tag,
             const std::string& file_name, std::vector<T>& target, size_t expected_size,
             Rest&&... rest) {
    if (target.size() != expected_size) {
        LOG_CRITICAL(tag, "wrong precomputation size for", file_name,
                     ":", target.size(), "/", expected_size);
    }

    const std::string path = GetFilePath(file_name);
    SaveFileAtomic(tag, path, [&](std::FILE* write_file) {
        return std::fwrite(target.data(), sizeof(T), expected_size, write_file) == expected_size;
    });

    SaveAll(tag, std::forward<Rest>(rest)...);
}


// LoadMultipleOrGenerate("step_tag", generate_func, "file_name", target, target_size, "file_name_2", target_2, target_size_2, ...)
template<typename Generator, typename... Triples>
void LoadMultipleOrGenerate(const std::string& step_tag,
                             Generator&& generate_func,
                             Triples&&... triples) {
    if (progress_hook) {
        progress_hook(step_tag);
    }
    if (no_file_io) {
        LOG_ALL(step_tag, "precompute ...");
        generate_func();
        LOG_MEMORY();
        return;
    }
    if (TryLoadAll(step_tag, std::forward<Triples>(triples)...)) {
        LOG_ALL(step_tag, "read from file");
        LOG_MEMORY();
        return;
    }

    LOG_ALL(step_tag, "precompute ...");
    generate_func();
    LOG_MEMORY();

    SaveAll(step_tag, std::forward<Triples>(triples)...);
}
