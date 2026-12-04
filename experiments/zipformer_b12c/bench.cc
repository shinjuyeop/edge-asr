#include "../zipformer_b11/ort_bench.h"

#include <array>
#include <cmath>
#include <iomanip>
#include <memory>
#include <sys/resource.h>

namespace fs = std::filesystem;

namespace {

struct Projection {
    std::vector<float> samples;
    std::string label;
    Ort::Session session{nullptr};
    std::unique_ptr<b11::Ports> ports;
    std::vector<int64_t> shape;
    size_t width = 0, sample_count = 0;
    double load_us;
    std::vector<double> times;

    Projection(const Ort::Env &env, const fs::path &folder, const std::string &variant,
               const fs::path &profile)
        : samples(b10c::binary<float>(folder / "input.f32")), label(folder.filename().string()) {
        auto options = b10c::options();
        if (!profile.empty()) {
            options.EnableProfiling(profile.c_str());
            const fs::path optimized = profile.string() + ".onnx";
            options.SetOptimizedModelFilePath(optimized.c_str());
        }
        const double start = b10c::wall_us();
        session = Ort::Session(env, (folder / (variant + ".onnx")).c_str(), options);
        load_us = b10c::wall_us() - start;
        ports = std::make_unique<b11::Ports>(session);
        if (ports->inputs.size() != 1 || ports->outputs.size() != 1)
            throw std::runtime_error("Expected a single activation input and output");
        const auto type = session.GetInputTypeInfo(0);
        shape = type.GetTensorTypeAndShapeInfo().GetShape();
        width = type.GetTensorTypeAndShapeInfo().GetElementCount();
        if (samples.size() % width != 0)
            throw std::runtime_error("Invalid shape for captured activation");
        sample_count = samples.size() / width;
    }

    Ort::Value input(size_t index) {
        const auto at = (index % sample_count) * width;
        return Ort::Value::CreateTensor(b11::memory(), samples.data() + at, width,
                                       shape.data(), shape.size());
    }

    Ort::Value run(Ort::Value &x) {
        auto output = session.Run(Ort::RunOptions{nullptr}, ports->inputs.data(), &x, 1,
                                  ports->outputs.data(), 1);
        return std::move(output.front());
    }
};

void compare(const Ort::Env &env, Projection &candidate, const fs::path &folder) {
    Ort::Session reference(env, (folder / "fp32.onnx").c_str(), b10c::options());
    const b11::Ports ports(reference);
    double se = 0, ae = 0, max = 0;
    size_t n = 0;
    for (size_t i = 0; i < candidate.sample_count; ++i) {
        auto input = candidate.input(i);
        auto value = candidate.run(input);
        const auto expected = reference.Run(Ort::RunOptions{nullptr}, ports.inputs.data(), &input, 1,
                                            ports.outputs.data(), 1);
        const auto count = value.GetTensorTypeAndShapeInfo().GetElementCount();
        if (count != expected.front().GetTensorTypeAndShapeInfo().GetElementCount())
            throw std::runtime_error("Unexpected candidate output shape");
        const float *a = value.GetTensorData<float>(), *b = expected.front().GetTensorData<float>();
        for (size_t at = 0; at < count; ++at) {
            const double difference = std::abs(double(a[at]) - b[at]);
            if (!std::isfinite(difference))
                throw std::runtime_error("Nonfinite result");
            se += difference * difference;
            ae += difference;
            max = std::max(max, difference);
        }
        n += count;
    }
    std::cout << "{\"values\":" << n << ",\"mae\":" << ae / n
              << ",\"rmse\":" << std::sqrt(se / n) << ",\"max_abs\":" << max << '}';
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc < 6)
            throw std::runtime_error("Usage: bench ORT VARIANT ITERATIONS PROFILE_OR_DASH CASE...");
        b10c::load_ort(argv[1]);
        const std::string variant = argv[2];
        const size_t iterations = std::stoul(argv[3]);
        const fs::path profile = std::string(argv[4]) == "-" ? fs::path{} : argv[4];
        if (iterations == 0 || (!profile.empty() && argc != 6))
            throw std::runtime_error("Invalid run count or profiling mode");
        const auto pool = b10c::pool(2);
        const Ort::Env env(pool, ORT_LOGGING_LEVEL_WARNING, "b12c");
        std::cout << std::setprecision(9) << "{\"initial_memory\":";
        b11::memory_stats();
        std::vector<std::unique_ptr<Projection>> cases;
        for (int i = 5; i < argc; ++i)
            cases.push_back(std::make_unique<Projection>(env, argv[i], variant, profile));
        std::cout << ",\"prepared_memory\":";
        b11::memory_stats();
        for (size_t i = 0; i < 64; ++i) {
            auto &test = *cases[i % cases.size()];
            auto value = test.input(i / cases.size());
            test.run(value);
        }
        std::vector<double> overall;
        const auto cpu_start = b10c::cpu_us();
        for (size_t i = 0; i < iterations; ++i) {
            auto &test = *cases[i % cases.size()];
            auto input = test.input(i / cases.size());
            const auto start = b10c::wall_us();
            auto value = test.run(input);
            const auto elapsed = b10c::wall_us() - start;
            test.times.push_back(elapsed);
            overall.push_back(elapsed);
        }
        const auto cpu_us = b10c::cpu_us() - cpu_start;
        struct rusage resources{};
        getrusage(RUSAGE_SELF, &resources);
        std::cout << ",\"steady_memory\":";
        b11::memory_stats();
        std::cout << ",\"peak_rss_kib_before_reference\":" << resources.ru_maxrss
                  << ",\"cpu_us\":" << cpu_us << ",\"wall_us\":";
        b11::stats(overall);
        std::cout << ",\"cases\":[";
        Ort::AllocatorWithDefaultOptions allocator;
        for (size_t i = 0; i < cases.size(); ++i) {
            auto &test = *cases[i];
            if (!profile.empty())
                test.session.EndProfilingAllocated(allocator);
            std::cout << (i ? "," : "") << "{\"id\":\"" << test.label
                      << "\",\"load_us\":" << test.load_us << ",\"wall_us\":";
            b11::stats(test.times);
            std::cout << ",\"error_vs_fp32\":";
            compare(env, test, argv[5 + i]);
            std::cout << '}';
        }
        std::cout << "]}\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
