#include "kernels.h"
#include "ort_session.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>

namespace {

using b10c::Spec;
namespace fs = std::filesystem;

struct Result {
    std::vector<double> wall, cpu;
};

void stats(const Result &times) {
    const auto emit = [](const char *name, std::vector<double> values) {
        std::sort(values.begin(), values.end());
        const auto p = [&](double q) { return values[std::ceil(q * values.size()) - 1]; };
        std::cout << '"' << name << "\":{\"p50\":" << p(0.50) << ",\"p95\":" << p(0.95)
                  << ",\"p99\":" << p(0.99) << '}';
    };
    std::cout << "{\"samples\":" << times.wall.size() << ',';
    emit("wall_us", times.wall);
    std::cout << ',';
    emit("cpu_us", times.cpu);
    std::cout << '}';
}

struct Case {
    Spec spec;
    std::array<Ort::Session, 2> sessions{Ort::Session{nullptr}, Ort::Session{nullptr}};
    std::array<double, 2> load_us{};
    std::vector<float> x;
    std::array<Result, 2> hot;
};

std::vector<Ort::Value> run(Ort::Session &session, Ort::Value &x, const char *const *outputs,
                            size_t count) {
    const char *input = "x";
    return session.Run(Ort::RunOptions{nullptr}, &input, &x, 1, outputs, count);
}

Ort::Value activation(const Ort::MemoryInfo &memory, float *values, size_t k) {
    const std::array<int64_t, 3> dims{2, 1, static_cast<int64_t>(k)};
    return Ort::Value::CreateTensor<float>(memory, values, 2 * k, dims.data(), dims.size());
}

struct Audit {
    size_t checked = 0, float_bit_differences = 0, integers_checked = 0, integer_differences = 0;
    size_t quantization_differences = 0, nonfinite_differences = 0;
    float maximum = 0;
    double candidate_pack_us = 0;
    Result quant, dot;
};

Audit audit(Case &test, const Ort::Env &env, const fs::path &dir, const Ort::MemoryInfo &memory) {
    Audit report;
    const auto k = test.spec.k, n = test.spec.n;
    std::unique_ptr<b10c::PackedWeights> packed;
    Ort::Session reference{nullptr};
    if (test.spec.kind == "int8") {
        const auto bytes = b10c::binary<int8_t>(dir / (test.spec.id + ".weights"));
        if (bytes.size() != k * n)
            throw std::runtime_error("Invalid weight buffer");
        const double start = b10c::wall_us();
        packed = std::make_unique<b10c::PackedWeights>(bytes.data(), k, n);
        report.candidate_pack_us = b10c::wall_us() - start;
        reference =
            Ort::Session{env, (dir / (test.spec.id + "-integer.onnx")).c_str(), b10c::options()};
    }
    std::vector<float> output(2 * n), bias(n), special(2 * k);
    std::vector<int8_t> rows(2 * k);
    std::vector<int32_t> ints(2 * n);
    const size_t actual = test.x.size() / (2 * k), samples = actual + 2;
    const char *y = "y";
    const std::array<const char *, 4> probes{"i", "q", "s", "z"};
    for (size_t step = 0; step < samples; ++step) {
        auto *data = step < actual ? test.x.data() + step * 2 * k : special.data();
        if (step == actual + 1) {
            for (size_t i = 0; i < 2 * k; ++i)
                data[i] = float(int(i % 241) - 120);
        }
        auto input = activation(memory, data, k);
        const auto a = run(test.sessions[0], input, &y, 1);
        const auto b = run(test.sessions[1], input, &y, 1);
        const auto *left = a[0].GetTensorData<float>();
        const auto *right = b[0].GetTensorData<float>();
        for (size_t i = 0; i < 2 * n; ++i) {
            ++report.checked;
            report.float_bit_differences += std::memcmp(left + i, right + i, sizeof(float)) != 0;
            if (std::isfinite(left[i]) && std::isfinite(right[i])) {
                report.maximum = std::max(report.maximum, std::abs(left[i] - right[i]));
            } else if (left[i] != right[i] && !(std::isnan(left[i]) && std::isnan(right[i]))) {
                ++report.nonfinite_differences;
            }
        }
        if (!packed)
            continue;
        const auto oracle = run(reference, input, probes.data(), probes.size());
        const double quant_cpu = b10c::cpu_us(), quant_start = b10c::wall_us();
        const auto q = b10c::quantize(data, k, rows.data());
        report.quant.wall.push_back(b10c::wall_us() - quant_start);
        report.quant.cpu.push_back(b10c::cpu_us() - quant_cpu);
        report.quantization_differences += q.scale != *oracle[2].GetTensorData<float>();
        report.quantization_differences += q.zero != *oracle[3].GetTensorData<uint8_t>();
        const auto *expected_q = oracle[1].GetTensorData<uint8_t>();
        for (size_t i = 0; i < 2 * k; ++i)
            report.quantization_differences +=
                rows[b10c::packed_activation_index(i / k, i % k)] + 128 != expected_q[i];
        const double dot_cpu = b10c::cpu_us(), dot_start = b10c::wall_us();
        packed->multiply(rows.data(), q.zero, 1, bias.data(), 0, n, output.data());
        report.dot.wall.push_back(b10c::wall_us() - dot_start);
        report.dot.cpu.push_back(b10c::cpu_us() - dot_cpu);
        packed->multiply(rows.data(), q.zero, 1, bias.data(), 0, n, output.data(), ints.data());
        const auto *expected_i = oracle[0].GetTensorData<int32_t>();
        report.integers_checked += 2 * n;
        for (size_t i = 0; i < 2 * n; ++i)
            report.integer_differences += ints[i] != expected_i[i];
    }
    return report;
}

void measure(Case &test, size_t arm, const Ort::MemoryInfo &memory, size_t step, Result *times) {
    const size_t k = test.spec.k;
    const size_t offset = (step % (test.x.size() / (2 * k))) * 2 * k;
    auto input = activation(memory, test.x.data() + offset, k);
    const char *output = "y";
    const double before_cpu = b10c::cpu_us(), before = b10c::wall_us();
    const auto result = run(test.sessions[arm], input, &output, 1);
    const double wall = b10c::wall_us() - before, cpu = b10c::cpu_us() - before_cpu;
    if (times) {
        times->wall.push_back(wall);
        times->cpu.push_back(cpu);
    }
}

} // namespace

int main(int argc, char **argv) try {
    if (argc != 6) {
        std::cerr << "bench ORT CUSTOM_OP_LIBRARY GRAPHS ACTIVATIONS THREADS\n";
        return 2;
    }
    const fs::path graphs = argv[3], taps = argv[4];
    const int threads = std::stoi(argv[5]);
    if (threads != 1 && threads != 2)
        throw std::runtime_error("Expected 1 or 2 workers");
    b10c::load_ort(argv[1]);
    const auto pool = b10c::pool(threads);
    const Ort::Env env{pool, ORT_LOGGING_LEVEL_WARNING, "b10c-kernels"};
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto stock = b10c::options(), candidate = b10c::options();
    candidate.RegisterCustomOpsLibrary(argv[2]);
    std::vector<Case> cases;
    for (const auto &spec : b10c::cases(graphs / "cases.tsv")) {
        auto &test = cases.emplace_back();
        test.spec = spec;
        test.x = b10c::binary<float>(taps / (spec.id + ".f32"));
        if (test.x.size() % (2 * spec.k))
            throw std::runtime_error("Bad activated row count");
        for (size_t arm = 0; arm < 2; ++arm) {
            const auto label = arm == 0 ? "-stock.onnx" : "-candidate.onnx";
            const double start = b10c::wall_us();
            test.sessions[arm] = Ort::Session{env, (graphs / (spec.id + label)).c_str(),
                                              arm == 0 ? stock : candidate};
            test.load_us[arm] = b10c::wall_us() - start;
        }
    }

    std::array<Result, 2> rotated;
    constexpr std::array<size_t, 4> sequence{0, 1, 1, 0};
    constexpr size_t repeats = 150, warmup = 30;
    for (auto &test : cases) {
        for (const auto arm : sequence) {
            for (size_t step = 0; step < warmup + repeats; ++step) {
                measure(test, arm, memory, step, step < warmup ? nullptr : &test.hot[arm]);
            }
        }
    }
    for (const auto arm : sequence) {
        for (size_t step = 0; step < warmup + repeats; ++step) {
            for (auto &test : cases) {
                if (test.spec.kind == "int8") {
                    measure(test, arm, memory, step, step < warmup ? nullptr : &rotated[arm]);
                }
            }
        }
    }
    std::cout << std::setprecision(9) << "{\"threads\":" << threads << ",\"rotated\":[";
    stats(rotated[0]);
    std::cout << ',';
    stats(rotated[1]);
    std::cout << "],\"cases\":{";
    bool first = true;
    for (auto &test : cases) {
        if (!first)
            std::cout << ',';
        first = false;
        const auto checked = audit(test, env, graphs, memory);
        std::cout << '"' << test.spec.id << "\":{\"session_init_us\":[" << test.load_us[0] << ','
                  << test.load_us[1] << "],\"hot\":[";
        stats(test.hot[0]);
        std::cout << ',';
        stats(test.hot[1]);
        std::cout << "],\"checked\":" << checked.checked
                  << ",\"float_bit_differences\":" << checked.float_bit_differences
                  << ",\"max_abs\":" << checked.maximum
                  << ",\"nonfinite_differences\":" << checked.nonfinite_differences
                  << ",\"integers_checked\":" << checked.integers_checked
                  << ",\"integer_differences\":" << checked.integer_differences
                  << ",\"quantization_differences\":" << checked.quantization_differences;
        if (test.spec.kind == "int8") {
            std::cout << ",\"candidate_pack_us\":" << checked.candidate_pack_us
                      << ",\"quantize_single_thread\":";
            stats(checked.quant);
            std::cout << ",\"dot_scale_single_thread\":";
            stats(checked.dot);
        }
        std::cout << '}';
    }
    std::cout << "}}\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
