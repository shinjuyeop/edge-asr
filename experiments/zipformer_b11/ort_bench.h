#pragma once

#include "../zipformer_b10c/ort_session.h"

#include <algorithm>
#include <iostream>
#include <numeric>
#include <unordered_map>

namespace b11 {

inline const Ort::MemoryInfo &memory() {
    static const auto info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    return info;
}

struct Ports {
    std::vector<Ort::AllocatedStringPtr> retained;
    std::vector<const char *> inputs, outputs;
    std::unordered_map<std::string, size_t> input_index, output_index;

    explicit Ports(const Ort::Session &session) {
        Ort::AllocatorWithDefaultOptions allocator;
        for (size_t i = 0; i < session.GetInputCount(); ++i) {
            const char *name = retained.emplace_back(session.GetInputNameAllocated(i, allocator)).get();
            inputs.push_back(name);
            input_index.emplace(name, i);
        }
        for (size_t i = 0; i < session.GetOutputCount(); ++i) {
            const char *name =
                retained.emplace_back(session.GetOutputNameAllocated(i, allocator)).get();
            outputs.push_back(name);
            output_index.emplace(name, i);
        }
    }

    std::vector<Ort::Value> run(Ort::Session &session, const std::vector<Ort::Value> &state) const {
        return session.Run(Ort::RunOptions{nullptr}, inputs.data(), state.data(), inputs.size(),
                           outputs.data(), outputs.size());
    }
};

inline size_t bytes_per_element(ONNXTensorElementDataType type) {
    switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        return sizeof(float);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
        return sizeof(int64_t);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
        return sizeof(bool);
    default:
        throw std::runtime_error("Unexpected tensor type");
    }
}

inline Ort::Value empty_tensor(const Ort::TypeInfo &type) {
    const auto info = type.GetTensorTypeAndShapeInfo();
    auto dims = info.GetShape();
    for (auto &size : dims) {
        if (size == -1)
            size = 1;
        if (size < 1)
            throw std::runtime_error("Invalid tensor dimension");
    }
    Ort::AllocatorWithDefaultOptions allocator;
    auto tensor = Ort::Value::CreateTensor(allocator, dims.data(), dims.size(), info.GetElementType());
    std::memset(tensor.GetTensorMutableRawData(), 0,
                tensor.GetTensorTypeAndShapeInfo().GetElementCount() *
                    bytes_per_element(info.GetElementType()));
    return tensor;
}

inline Ort::Value view(const Ort::Value &value) {
    const auto spec = value.GetTensorTypeAndShapeInfo();
    const auto shape = spec.GetShape();
    // ORT's non-owning constructor takes void*. Run treats this alias only as an
    // input.
    return Ort::Value::CreateTensor(memory(), const_cast<void *>(value.GetTensorRawData()),
                                    spec.GetElementCount() * bytes_per_element(spec.GetElementType()),
                                    shape.data(), shape.size(), spec.GetElementType());
}

inline bool same(const Ort::Value &a, const Ort::Value &b) {
    const auto x = a.GetTensorTypeAndShapeInfo(), y = b.GetTensorTypeAndShapeInfo();
    return x.GetElementType() == y.GetElementType() && x.GetShape() == y.GetShape() &&
           std::memcmp(a.GetTensorRawData(), b.GetTensorRawData(),
                       x.GetElementCount() * bytes_per_element(x.GetElementType())) == 0;
}

inline void stats(std::vector<double> samples) {
    if (samples.empty())
        throw std::runtime_error("No timing samples");
    std::sort(samples.begin(), samples.end());
    const auto p = [&](double q) {
        const double index = (samples.size() - 1) * q;
        const auto a = static_cast<size_t>(index), b = std::min(a + 1, samples.size() - 1);
        return samples[a] + (samples[b] - samples[a]) * (index - a);
    };
    std::cout << "{\"n\":" << samples.size()
              << ",\"sum\":" << std::accumulate(samples.begin(), samples.end(), 0.0)
              << ",\"p50\":" << p(0.5) << ",\"p95\":" << p(0.95) << ",\"p99\":" << p(0.99) << '}';
}

inline void memory_stats() {
    std::ifstream file("/proc/self/smaps_rollup");
    std::string name, rest;
    std::map<std::string, long> sizes;
    while (file >> name && std::getline(file, rest)) {
        if (name == "Rss:" || name == "Pss:" || name == "Private_Dirty:")
            sizes[name.substr(0, name.size() - 1)] = std::stol(rest);
    }
    if (sizes.size() != 3)
        throw std::runtime_error("Could not read smaps_rollup");
    std::cout << "{\"rss_kib\":" << sizes.at("Rss") << ",\"pss_kib\":" << sizes.at("Pss")
              << ",\"private_dirty_kib\":" << sizes.at("Private_Dirty") << '}';
}

} // namespace b11
