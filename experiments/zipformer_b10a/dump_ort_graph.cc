// Inspect the optimized graph and shared input state using sherpa-onnx's ORT.
#include "onnxruntime_c_api.h"
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <unistd.h>

const OrtApi* api;

void check(OrtStatus* status) {
    if (status == nullptr) return;
    std::fprintf(stderr, "%s\n", api->GetErrorMessage(status));
    api->ReleaseStatus(status);
    std::exit(1);
}

struct Tensor {
    ONNXTensorElementDataType type{};
    size_t elements{};
    std::vector<int64_t> shape;
    void* data = nullptr;
};

Tensor describe(const OrtTensorTypeAndShapeInfo* info) {
    Tensor tensor;
    check(api->GetTensorElementType(info, &tensor.type));
    size_t dimensions = 0;
    check(api->GetDimensionsCount(info, &dimensions));
    tensor.shape.resize(dimensions);
    check(api->GetDimensions(info, tensor.shape.data(), dimensions));
    return tensor;
}

Tensor view(OrtValue* value) {
    OrtTensorTypeAndShapeInfo* shape = nullptr;
    check(api->GetTensorTypeAndShape(value, &shape));
    Tensor tensor = describe(shape);
    check(api->GetTensorShapeElementCount(shape, &tensor.elements));
    check(api->GetTensorMutableData(value, &tensor.data));
    api->ReleaseTensorTypeAndShapeInfo(shape);
    return tensor;
}

struct Difference {
    int first_chunk = -1;
    double max_abs = 0;
    double max_mae = 0;
    double max_rel = 0;

    void inspect(const Tensor& a, const Tensor& b, int chunk) {
        if (a.type != b.type || a.shape != b.shape) {
            std::fputs("Encoder output type or shape changed\n", stderr);
            std::exit(1);
        }
        if (a.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
            if (std::memcmp(a.data, b.data, a.elements * sizeof(int64_t)) != 0) {
                std::fputs("processed lengths changed\n", stderr);
                std::exit(1);
            }
            return;
        }
        if (a.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) std::exit(1);
        if (first_chunk < 0 && std::memcmp(a.data, b.data, a.elements * sizeof(float)) != 0) {
            first_chunk = chunk;
        }
        const auto* lhs = static_cast<const float*>(a.data);
        const auto* rhs = static_cast<const float*>(b.data);
        double absolute_sum = 0;
        for (size_t i = 0; i < a.elements; ++i) {
            const double diff = std::abs(double(lhs[i]) - rhs[i]);
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / std::max(std::abs(double(lhs[i])), 1e-6));
            absolute_sum += diff;
        }
        if (a.elements) max_mae = std::max(max_mae, absolute_sum / a.elements);
    }
};

void compare(OrtSession* baseline, OrtSession* candidate) {
    OrtAllocator* allocator = nullptr;
    check(api->GetAllocatorWithDefaultOptions(&allocator));
    size_t inputs = 0, outputs = 0;
    check(api->SessionGetInputCount(baseline, &inputs));
    check(api->SessionGetOutputCount(baseline, &outputs));
    if (inputs != 117 || inputs != outputs) std::exit(1);
    std::vector<const char*> input_names(inputs), output_names(outputs);
    std::vector<OrtValue*> feed(inputs), result_a(outputs), result_b(outputs);
    std::vector<Difference> differences(outputs);
    for (size_t i = 0; i < inputs; ++i) {
        char* input = nullptr;
        char* output = nullptr;
        check(api->SessionGetInputName(baseline, i, allocator, &input));
        check(api->SessionGetOutputName(baseline, i, allocator, &output));
        input_names[i] = input;
        output_names[i] = output;
        OrtTypeInfo* type = nullptr;
        const OrtTensorTypeAndShapeInfo* shape = nullptr;
        check(api->SessionGetInputTypeInfo(baseline, i, &type));
        check(api->CastTypeInfoToTensorInfo(type, &shape));
        Tensor spec = describe(shape);
        for (auto& dim : spec.shape) if (dim < 0) dim = 1;
        check(api->CreateTensorAsOrtValue(allocator, spec.shape.data(), spec.shape.size(), spec.type, &feed[i]));
        Tensor value = view(feed[i]);
        if (value.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            std::memset(value.data, 0, value.elements * sizeof(float));
        } else if (value.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
            std::memset(value.data, 0, value.elements * sizeof(int64_t));
        } else {
            std::exit(1);
        }
        api->ReleaseTypeInfo(type);
    }
    const Tensor feature = view(feed[0]);
    auto* activation = static_cast<float*>(feature.data);
    std::mt19937 random(122);
    std::uniform_real_distribution<float> samples(-2.0f, 2.0f);
    constexpr int chunks = 32;
    for (int i = 0; i < chunks; ++i) {
        for (size_t j = 0; j < feature.elements; ++j) {
            activation[j] = i >= 12 && i < 17 ? 0 : samples(random);
        }
        check(api->Run(baseline, nullptr, input_names.data(), feed.data(), inputs,
                       output_names.data(), outputs, result_a.data()));
        check(api->Run(candidate, nullptr, input_names.data(), feed.data(), inputs,
                       output_names.data(), outputs, result_b.data()));
        for (size_t k = 0; k < outputs; ++k) {
            differences[k].inspect(view(result_a[k]), view(result_b[k]), i);
            api->ReleaseValue(result_b[k]);
            result_b[k] = nullptr;
            if (k != 0) {
                api->ReleaseValue(feed[k]);
                feed[k] = result_a[k];
            } else {
                api->ReleaseValue(result_a[k]);
            }
            result_a[k] = nullptr;
        }
    }
    std::printf("{\"ort\":\"1.28.2\",\"chunks\":%d,\"outputs\":{\n", chunks);
    for (size_t i = 0; i < outputs; ++i) {
        const auto& diff = differences[i];
        std::printf("\"%s\":{\"first_different_chunk\":%d,\"max_abs\":%.9g,\"max_mae\":%.9g,\"max_relative\":%.9g}%s\n",
                    output_names[i], diff.first_chunk, diff.max_abs, diff.max_mae, diff.max_rel,
                    i + 1 == outputs ? "" : ",");
        api->ReleaseValue(feed[i]);
        check(api->AllocatorFree(allocator, const_cast<char*>(input_names[i])));
        check(api->AllocatorFree(allocator, const_cast<char*>(output_names[i])));
    }
    std::puts("}}");
}

int main(int argc, char** argv) {
    const bool comparing = argc == 5 && std::strcmp(argv[2], "--compare") == 0;
    if (!comparing && (argc != 4 || access(argv[3], F_OK) == 0)) {
        std::fputs("usage: dump_ort_graph libonnxruntime.so [--compare] source.onnx target.onnx\n", stderr);
        return 2;
    }
    void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        std::fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    auto entry = reinterpret_cast<const OrtApiBase* (*)()>(dlsym(library, "OrtGetApiBase"));
    if (!entry || std::strcmp(entry()->GetVersionString(), "1.28.2") != 0) {
        std::fputs("ORT 1.28.2 is required\n", stderr);
        return 1;
    }
    api = entry()->GetApi(ORT_API_VERSION);
    if (!api) return 1;
    OrtEnv* env = nullptr;
    OrtSessionOptions* options = nullptr;
    OrtSession* session = nullptr;
    check(api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "b10a", &env));
    check(api->CreateSessionOptions(&options));
    check(api->SetIntraOpNumThreads(options, 2));
    check(api->AddSessionConfigEntry(options, "session.intra_op.allow_spinning", "0"));
    check(api->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL));
    if (comparing) {
        OrtSession* candidate = nullptr;
        check(api->CreateSession(env, argv[3], options, &session));
        check(api->CreateSession(env, argv[4], options, &candidate));
        compare(session, candidate);
        api->ReleaseSession(candidate);
    } else {
        check(api->SetOptimizedModelFilePath(options, argv[3]));
        check(api->CreateSession(env, argv[2], options, &session));
    }
    api->ReleaseSession(session);
    api->ReleaseSessionOptions(options);
    api->ReleaseEnv(env);
    return 0;
}
