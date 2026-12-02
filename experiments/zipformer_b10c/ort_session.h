#pragma once

#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"

#include <dlfcn.h>

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace b10c {

inline void load_ort(const char *path) {
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle)
        throw std::runtime_error(dlerror());
    using Entry = const OrtApiBase *(*)();
    const auto entry = reinterpret_cast<Entry>(dlsym(handle, "OrtGetApiBase"));
    if (!entry || std::strcmp(entry()->GetVersionString(), "1.28.2") != 0) {
        throw std::runtime_error("Expected the deployed ORT 1.28.2");
    }
    const auto *api = entry()->GetApi(ORT_API_VERSION);
    if (!api)
        throw std::runtime_error("ORT API unavailable");
    Ort::InitApi(api);
}

inline Ort::ThreadingOptions pool(int threads) {
    Ort::ThreadingOptions result;
    result.SetGlobalIntraOpNumThreads(threads).SetGlobalInterOpNumThreads(1).SetGlobalSpinControl(
        0);
    return result;
}

inline Ort::SessionOptions options() {
    Ort::SessionOptions result;
    result.DisablePerSessionThreads().SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    return result;
}

struct Spec {
    std::string id, kind;
    size_t k, n, tap;
};

inline std::vector<Spec> cases(const std::filesystem::path &path) {
    std::ifstream file(path);
    std::vector<Spec> result;
    Spec row;
    while (file >> row.id >> row.kind >> row.k >> row.n >> row.tap)
        result.push_back(row);
    if (!file.eof() || result.empty())
        throw std::runtime_error("Invalid operator cases TSV");
    return result;
}

template <typename T> std::vector<T> binary(const std::filesystem::path &path) {
    const auto bytes = std::filesystem::file_size(path);
    if (!bytes || bytes % sizeof(T))
        throw std::runtime_error("Incorrect binary size: " + path.string());
    std::vector<T> result(bytes / sizeof(T));
    std::ifstream file(path, std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(result.data()), bytes)) {
        throw std::runtime_error("Cannot read: " + path.string());
    }
    return result;
}

inline double wall_us() {
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline double cpu_us() {
    timespec now{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &now);
    return double(now.tv_sec) * 1e6 + double(now.tv_nsec) / 1000;
}

} // namespace b10c
