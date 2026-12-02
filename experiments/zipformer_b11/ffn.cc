#include "../zipformer_b10c/kernels.h"
#include "ort_bench.h"

#include <pthreadpool.h>
#include <xnnpack.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <memory>

namespace fs = std::filesystem;

namespace {

void checked(xnn_status status) {
    if (status != xnn_status_success)
        throw std::runtime_error("XNNPACK status " + std::to_string(status));
}

using Operator = std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)>;

struct Linear {
    size_t k, n;
    pthreadpool_t pool;
    Operator op{nullptr, xnn_delete_operator};
    std::unique_ptr<void, decltype(&std::free)> workspace{nullptr, std::free};
    std::vector<int8_t> interleaved, rows;
    std::array<xnn_quantization_params, 2 + XNN_EXTRA_QUANTIZATION_PARAMS> qparams{};
    double pack_us = 0;
    size_t workspace_bytes = 0;

    Linear(const fs::path &input, size_t k, size_t n, pthreadpool_t pool)
        : k(k), n(n), pool(pool), interleaved(2 * k), rows(2 * k + XNN_EXTRA_BYTES) {
        const auto weights = b10c::binary<int8_t>(input.string() + ".i8");
        const auto metadata = b10c::binary<float>(input.string() + ".f32");
        if (weights.size() != k * n || metadata.size() != n + 1 || k % 4)
            throw std::runtime_error("Invalid projection assets");
        op = make(weights, std::vector<float>(n, metadata[0]), metadata.data() + 1, &pack_us);
        checked(xnn_reshape_fully_connected_nc_qd8_f32_qc8w(op.get(), 2, &workspace_bytes, pool));
        if (workspace_bytes) {
            workspace.reset(std::aligned_alloc(64, (workspace_bytes + 63) / 64 * 64));
            if (!workspace)
                throw std::bad_alloc();
        }
    }

    Operator make(const std::vector<int8_t> &weights, const std::vector<float> &scales,
                  const float *bias, double *elapsed = nullptr) const {
        const float inf = std::numeric_limits<float>::infinity();
        xnn_operator_t raw = nullptr;
        const double start = b10c::wall_us();
        auto status = xnn_create_fully_connected_nc_qd8_f32_qc8w(
            k, n, k, n, scales.data(), weights.data(), bias, -inf, inf, XNN_FLAG_DONT_SPIN_WORKERS,
            nullptr, &raw);
        if (elapsed)
            *elapsed = b10c::wall_us() - start;
        Operator result(raw, xnn_delete_operator);
        checked(status);
        return result;
    }

    void prepare(const float *input) {
        const auto quantized = b10c::quantize(input, k, interleaved.data());
        if (!quantized.finite)
            throw std::runtime_error("Activation outside finite INT8 range");
        for (size_t at = 0; at < k; at += 4)
            for (size_t row = 0; row < 2; ++row)
                std::memcpy(rows.data() + row * k + at,
                            interleaved.data() + b10c::packed_activation_index(row, at), 4);
        qparams.fill({quantized.zero - 128, quantized.scale});
    }

    void run(const float *input, float *output) {
        prepare(input);
        checked(xnn_setup_fully_connected_nc_qd8_f32_qc8w(op.get(), rows.data(), output,
                                                          workspace.get(), qparams.data()));
        checked(xnn_run_operator(op.get(), pool));
    }

    size_t verify_integer(const fs::path &input_path, const float *input) {
        const auto weights = b10c::binary<int8_t>(input_path.string() + ".i8");
        const auto debug = make(weights, std::vector<float>(n, 1.0f), nullptr);
        size_t size = 0;
        checked(xnn_reshape_fully_connected_nc_qd8_f32_qc8w(debug.get(), 2, &size, pool));
        if (size != workspace_bytes)
            throw std::runtime_error("Integer verification workspace differs");
        prepare(input);
        const auto zero = qparams[0].zero_point;
        qparams.fill({zero, 1.0f});
        std::vector<float> observed(2 * n);
        checked(xnn_setup_fully_connected_nc_qd8_f32_qc8w(debug.get(), rows.data(), observed.data(),
                                                          workspace.get(), qparams.data()));
        checked(xnn_run_operator(debug.get(), pool));
        size_t differences = 0;
        for (size_t row = 0; row < 2; ++row) {
            for (size_t col = 0; col < n; ++col) {
                int32_t expected = 0;
                for (size_t depth = 0; depth < k; ++depth)
                    expected += (rows[row * k + depth] - zero) * weights[col * k + depth];
                if (std::abs(expected) >= (1 << 24))
                    throw std::runtime_error("Integer outside exact FP32 representation");
                differences += (observed[row * n + col] != static_cast<float>(expected));
            }
        }
        return differences;
    }
};

struct Block {
    fs::path folder;
    size_t k = 0, n = 0, samples;
    std::vector<float> inputs, reference, dense, activated, output;
    Ort::Session session{nullptr};
    std::unique_ptr<b11::Ports> ports;
    std::unique_ptr<Linear> first, second;
    Ort::Value dense_value{nullptr}, active_value{nullptr};
    double init_us = 0;

    Block(const Ort::Env &env, const fs::path &directory, const fs::path &taps, const std::string &id,
          pthreadpool_t pool)
        : folder(directory / id), inputs(b10c::binary<float>(taps / (id + "-x.f32"))),
          reference(b10c::binary<float>(taps / (id + "-y.f32"))) {
        std::ifstream dims(folder / "dims.txt");
        if (!(dims >> k >> n) || k == 0 || n == 0 || inputs.size() % (2 * k) ||
            inputs.size() != reference.size())
            throw std::runtime_error("Invalid FFN inputs");
        samples = inputs.size() / (2 * k);
        const double started = b10c::wall_us();
        session =
            Ort::Session(env, (folder / (pool ? "swoosh.onnx" : "ffn.onnx")).c_str(), b10c::options());
        ports = std::make_unique<b11::Ports>(session);
        if (pool) {
            first = std::make_unique<Linear>(folder / "in", k, n, pool);
            second = std::make_unique<Linear>(folder / "out", n, k, pool);
            dense.resize(2 * n);
            activated.resize(2 * n);
            output.resize(2 * k);
            dense_value = tensor(dense.data(), n);
            active_value = tensor(activated.data(), n);
        }
        init_us = b10c::wall_us() - started;
    }

    static Ort::Value tensor(float *data, size_t width) {
        const std::array<int64_t, 3> shape{2, 1, static_cast<int64_t>(width)};
        return Ort::Value::CreateTensor<float>(b11::memory(), data, 2 * width, shape.data(),
                                               shape.size());
    }

    void run_xnn(const float *x) {
        first->run(x, dense.data());
        session.Run(Ort::RunOptions{nullptr}, ports->inputs.data(), &dense_value, 1,
                    ports->outputs.data(), &active_value, 1);
        second->run(activated.data(), output.data());
    }

    Ort::Value run_ort(float *x) {
        auto input = tensor(x, k);
        auto outputs = session.Run(Ort::RunOptions{nullptr}, ports->inputs.data(), &input, 1,
                                   ports->outputs.data(), 1);
        return std::move(outputs.front());
    }
};

struct Error {
    size_t n = 0, different = 0;
    double squared = 0, largest = 0;
    void add(const float *a, const float *b, size_t count) {
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
                throw std::runtime_error("Nonfinite FFN output");
            const double e = std::abs(static_cast<double>(a[i]) - b[i]);
            largest = std::max(largest, e);
            squared += e * e;
            different += std::memcmp(a + i, b + i, sizeof(float)) != 0;
            ++n;
        }
    }
};

} // namespace

int main(int argc, char **argv) try {
    if (argc != 8)
        throw std::runtime_error("Usage: ffn ORT GRAPHS TAPS ort|xnn hot|rotating STEPS verify|timing");
    const std::string engine = argv[4], mode = argv[5], scope = argv[7];
    if ((engine != "ort" && engine != "xnn") || (mode != "hot" && mode != "rotating") ||
        (scope != "verify" && scope != "timing"))
        throw std::runtime_error("Unknown engine or mode");
    const size_t iterations = std::stoul(argv[6]);
    if (iterations < 64)
        throw std::runtime_error("Too few iterations");
    const fs::path graphs = argv[2], taps = argv[3];
    b10c::load_ort(argv[1]);
    Ort::Env env{b10c::pool(2), ORT_LOGGING_LEVEL_WARNING, "b11-ffn"};
    using Pool = std::unique_ptr<pthreadpool, decltype(&pthreadpool_destroy)>;
    Pool pool(nullptr, pthreadpool_destroy);
    if (engine == "xnn") {
        checked(xnn_initialize(nullptr));
        pool.reset(pthreadpool_create(2));
        if (!pool)
            throw std::runtime_error("Cannot create two-worker pool");
    }
    const size_t layers = mode == "hot" ? 1 : 8;
    std::vector<Block> blocks;
    blocks.reserve(layers);
    for (size_t i = 0; i < layers; ++i)
        blocks.emplace_back(env, graphs, taps, "ffn-" + std::to_string(i), pool.get());
    std::vector<double> wall, cpu;
    wall.reserve(iterations);
    cpu.reserve(iterations);
    constexpr size_t warmup = 96;
    for (size_t i = 0; i < iterations + warmup; ++i) {
        auto &block = blocks[i % layers];
        const auto sample = (i / layers) % block.samples;
        auto *x = block.inputs.data() + sample * 2 * block.k;
        const double started_cpu = b10c::cpu_us(), started = b10c::wall_us();
        if (pool)
            block.run_xnn(x);
        else
            block.run_ort(x);
        const double elapsed = b10c::wall_us() - started, elapsed_cpu = b10c::cpu_us() - started_cpu;
        if (i >= warmup) {
            wall.push_back(elapsed);
            cpu.push_back(elapsed_cpu);
        }
    }
    std::cout << std::setprecision(10) << "{\"engine\":\"" << engine << "\",\"scope\":\"" << mode
              << "\",\"threads\":2,\"layers\":" << layers << ",\"warmup\":" << warmup
              << ",\"wall_us\":";
    b11::stats(wall);
    std::cout << ",\"cpu_us\":";
    b11::stats(cpu);
    std::cout << ",\"memory_after_timing\":";
    b11::memory_stats();
    std::cout << ",\"blocks\":[";
    for (size_t i = 0; i < blocks.size(); ++i) {
        auto &block = blocks[i];
        if (i)
            std::cout << ',';
        std::cout << "{\"k\":" << block.k << ",\"n\":" << block.n << ",\"init_us\":" << block.init_us;
        if (pool)
            std::cout << ",\"xnn_create_pack_us\":" << block.first->pack_us + block.second->pack_us
                      << ",\"xnn_workspace_bytes\":"
                      << block.first->workspace_bytes + block.second->workspace_bytes;
        if (scope == "verify") {
            Error error;
            size_t integer_diff = 0;
            for (size_t j = 0; j < block.samples; ++j) {
                auto *x = block.inputs.data() + j * 2 * block.k;
                const auto *expected = block.reference.data() + j * 2 * block.k;
                if (pool) {
                    block.run_xnn(x);
                    error.add(expected, block.output.data(), 2 * block.k);
                    if (j == 0) {
                        integer_diff = block.first->verify_integer(block.folder / "in", x);
                        integer_diff +=
                            block.second->verify_integer(block.folder / "out", block.activated.data());
                    }
                } else {
                    auto result = block.run_ort(x);
                    error.add(expected, result.GetTensorData<float>(), 2 * block.k);
                }
            }
            std::cout << ",\"fp32_values\":" << error.n << ",\"fp32_bitdiff\":" << error.different
                      << ",\"fp32_max_abs\":" << error.largest
                      << ",\"fp32_rmse\":" << std::sqrt(error.squared / error.n);
            if (pool)
                std::cout << ",\"scalar_integer_values\":" << 2 * (block.k + block.n)
                          << ",\"scalar_integer_differences\":" << integer_diff;
        }
        std::cout << '}';
    }
    std::cout << "]}\n";
    return 0;
} catch (const std::exception &exception) {
    std::cerr << exception.what() << '\n';
    return 1;
}
