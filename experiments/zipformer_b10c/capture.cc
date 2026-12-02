#include "ort_session.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>

int main(int argc, char **argv) try {
    const bool compare = argc == 6;
    if (argc != 5 && !compare) {
        std::cerr << "capture ORT GRAPHS FEATURES OUTPUT, or capture ORT FEATURES BASELINE "
                     "CANDIDATE LIBRARY\n";
        return 2;
    }
    namespace fs = std::filesystem;
    const fs::path features = argv[compare ? 2 : 3];
    const fs::path graphs = compare ? fs::path{} : fs::path(argv[2]);
    const fs::path source = compare ? fs::path(argv[3]) : graphs / "activation-encoder.onnx";
    const fs::path output = compare ? fs::path{} : fs::path(argv[4]);
    if (!compare && !fs::create_directories(output))
        throw std::runtime_error("Output must be new");
    b10c::load_ort(argv[1]);
    const auto pool = b10c::pool(2);
    const Ort::Env env{pool, ORT_LOGGING_LEVEL_WARNING, "b10c-activation"};
    Ort::Session session{env, source.c_str(), b10c::options()};
    Ort::Session alternative{nullptr};
    if (compare) {
        auto options = b10c::options();
        options.RegisterCustomOpsLibrary(argv[5]);
        alternative = Ort::Session{env, argv[4], options};
    }
    const auto specs = compare ? std::vector<b10c::Spec>{} : b10c::cases(graphs / "cases.tsv");
    Ort::AllocatorWithDefaultOptions allocator;
    constexpr size_t state_ports = 117, features_per_chunk = 45 * 80;
    const size_t outputs = session.GetOutputCount();
    if (session.GetInputCount() != state_ports ||
        (compare ? outputs != state_ports : outputs <= state_ports)) {
        throw std::runtime_error("Encoder input/output count changed");
    }
    if (compare &&
        (alternative.GetInputCount() != state_ports || alternative.GetOutputCount() != state_ports))
        throw std::runtime_error("Candidate Encoder input/output count changed");

    std::vector<Ort::AllocatedStringPtr> names;
    std::vector<const char *> in, out;
    for (size_t i = 0; i < state_ports; ++i) {
        in.push_back(names.emplace_back(session.GetInputNameAllocated(i, allocator)).get());
    }
    for (size_t i = 0; i < outputs; ++i) {
        out.push_back(names.emplace_back(session.GetOutputNameAllocated(i, allocator)).get());
    }
    if (std::string(in[0]) != "x")
        throw std::runtime_error("Encoder feature port changed");
    for (size_t i = 1; i < state_ports; ++i) {
        if (std::string("new_") + in[i] != out[i]) {
            throw std::runtime_error("Encoder cache order changed at " + std::string(in[i]));
        }
    }

    std::vector<std::ofstream> taps;
    for (const auto &spec : specs) {
        if (spec.tap < state_ports || spec.tap >= outputs)
            throw std::runtime_error("Invalid activation tap");
        taps.emplace_back(output / (spec.id + ".f32"), std::ios::binary);
        taps.back().exceptions(std::ios::badbit | std::ios::failbit);
    }
    const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    constexpr std::array<const char *, 4> corpus{"normal", "low-volume", "natural",
                                                 "silence-resume"};
    constexpr std::array<int64_t, 3> xshape{1, 45, 80};
    std::vector<double> timings[2];
    std::array<size_t, 117> differences{};
    std::cout << "{\"scope\":\""
              << (compare ? "same_input_cache_ORT_Run_AB_BA"
                          : "deployed_ORT_with_added_graph_outputs")
              << "\",\"chunks\":{";
    for (size_t index = 0; index < corpus.size(); ++index) {
        const auto label = corpus[index];
        auto features_data = b10c::binary<float>(features / (std::string(label) + ".f32"));
        if (features_data.size() % features_per_chunk)
            throw std::runtime_error("Invalid fbank windows");
        const auto steps = features_data.size() / features_per_chunk;
        if (index)
            std::cout << ',';
        std::cout << '"' << label << "\":" << steps;
        std::vector<Ort::Value> state;
        state.emplace_back(nullptr);
        for (size_t port = 1; port < state_ports; ++port) {
            const auto type = session.GetInputTypeInfo(port);
            const auto info = type.GetTensorTypeAndShapeInfo();
            auto dims = info.GetShape();
            size_t elements = 1;
            for (auto &dim : dims) {
                if (dim == -1)
                    dim = 1;
                if (dim <= 0)
                    throw std::runtime_error("Invalid cache dimension");
                elements *= dim;
            }
            auto value = Ort::Value::CreateTensor(allocator, dims.data(), dims.size(),
                                                  info.GetElementType());
            if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                std::memset(value.GetTensorMutableData<float>(), 0, elements * sizeof(float));
            } else if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
                std::memset(value.GetTensorMutableData<int64_t>(), 0, elements * sizeof(int64_t));
            } else {
                throw std::runtime_error("Invalid cache type");
            }
            state.push_back(std::move(value));
        }
        for (size_t step = 0; step < steps; ++step) {
            state[0] = Ort::Value::CreateTensor<float>(
                memory, features_data.data() + step * features_per_chunk, features_per_chunk,
                xshape.data(), xshape.size());
            const auto execute = [&](Ort::Session &selected, size_t arm) {
                const double start = b10c::wall_us();
                auto values = selected.Run(Ort::RunOptions{nullptr}, in.data(), state.data(),
                                           in.size(), out.data(), out.size());
                if (compare)
                    timings[arm].push_back(b10c::wall_us() - start);
                return values;
            };
            std::vector<Ort::Value> result, candidate;
            if (compare && step % 2) {
                candidate = execute(alternative, 1);
                result = execute(session, 0);
            } else {
                result = execute(session, 0);
                if (compare)
                    candidate = execute(alternative, 1);
            }
            if (compare) {
                for (size_t port = 0; port < outputs; ++port) {
                    const auto lhs = result[port].GetTensorTypeAndShapeInfo();
                    const auto rhs = candidate[port].GetTensorTypeAndShapeInfo();
                    if (lhs.GetShape() != rhs.GetShape() ||
                        lhs.GetElementType() != rhs.GetElementType())
                        throw std::runtime_error("Candidate output tensor type or shape changed");
                    const bool real = lhs.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
                    if (!real && lhs.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
                        throw std::runtime_error("Unexpected output type");
                    const size_t bytes =
                        lhs.GetElementCount() * (real ? sizeof(float) : sizeof(int64_t));
                    const void *x =
                        real ? static_cast<const void *>(result[port].GetTensorData<float>())
                             : static_cast<const void *>(result[port].GetTensorData<int64_t>());
                    const void *y =
                        real ? static_cast<const void *>(candidate[port].GetTensorData<float>())
                             : static_cast<const void *>(candidate[port].GetTensorData<int64_t>());
                    differences[port] += std::memcmp(x, y, bytes) != 0;
                }
            }
            for (size_t i = 0; i < specs.size(); ++i) {
                const auto &spec = specs[i];
                const auto &value = result[spec.tap];
                if (value.GetTensorTypeAndShapeInfo().GetElementCount() != 2 * spec.k) {
                    throw std::runtime_error("Invalid tapped activation dimension");
                }
                taps[i].write(reinterpret_cast<const char *>(value.GetTensorData<float>()),
                              2 * spec.k * sizeof(float));
            }
            for (size_t i = 1; i < state_ports; ++i)
                state[i] = std::move(result[i]);
        }
    }
    std::cout << '}';
    if (compare) {
        std::cout << ",\"changed_ports\":{";
        bool first = true;
        for (size_t port = 0; port < differences.size(); ++port) {
            if (!differences[port])
                continue;
            if (!first)
                std::cout << ',';
            first = false;
            std::cout << '"' << out[port] << "\":" << differences[port];
        }
        std::cout << "},\"encoder_ms\":[";
        for (size_t arm = 0; arm < 2; ++arm) {
            auto &data = timings[arm];
            std::sort(data.begin(), data.end());
            const auto p = [&](double q) { return data[std::ceil(q * data.size()) - 1] / 1000; };
            if (arm)
                std::cout << ',';
            std::cout << "{\"p50\":" << p(.50) << ",\"p95\":" << p(.95) << ",\"p99\":" << p(.99)
                      << '}';
        }
        std::cout << ']';
    }
    std::cout << "}\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
