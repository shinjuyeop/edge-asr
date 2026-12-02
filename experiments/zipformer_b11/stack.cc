#include "ort_bench.h"

#include <array>
#include <iomanip>

namespace fs = std::filesystem;

namespace {

struct Measurement {
    std::vector<double> wall, cpu;
    std::vector<size_t> changed;
};

struct Stack {
    Ort::Session session;
    b11::Ports ports;
    bool preallocated;
    std::vector<Ort::Value> state, alternate;

    Stack(const Ort::Env &env, const fs::path &model, bool preallocated)
        : session(env, model.c_str(), b10c::options()), ports(session), preallocated(preallocated) {}

    void reset() {
        state.clear();
        alternate.clear();
        for (size_t i = 0; i < ports.outputs.size(); ++i) {
            state.push_back(b11::empty_tensor(session.GetOutputTypeInfo(i)));
            if (preallocated)
                alternate.push_back(b11::empty_tensor(session.GetOutputTypeInfo(i)));
        }
    }

    void run(const b11::Ports &base, const std::vector<Ort::Value> &base_inputs,
             const std::vector<Ort::Value> &base_outputs) {
        std::vector<Ort::Value> inputs;
        inputs.reserve(ports.inputs.size());
        for (const char *name : ports.inputs) {
            auto prev = ports.output_index.find(std::string("new_") + name);
            if (prev != ports.output_index.end()) {
                inputs.push_back(b11::view(state[prev->second]));
            } else {
                auto base_input = base.input_index.find(name);
                inputs.push_back(b11::view(base_input == base.input_index.end()
                                               ? base_outputs[base.output_index.at(name)]
                                               : base_inputs[base_input->second]));
            }
        }
        if (preallocated) {
            session.Run(Ort::RunOptions{nullptr}, ports.inputs.data(), inputs.data(), inputs.size(),
                        ports.outputs.data(), alternate.data(), alternate.size());
            state.swap(alternate);
        } else {
            state = ports.run(session, inputs);
        }
    }
};

struct Tap {
    size_t input, output;
    std::ofstream x, y;
    Tap(const b11::Ports &ports, const fs::path &folder, const std::string &id,
        const std::string &source, const std::string &target)
        : input(ports.output_index.at(source)), output(ports.output_index.at(target)),
          x(folder / (id + "-x.f32"), std::ios::binary), y(folder / (id + "-y.f32"), std::ios::binary) {
        x.exceptions(std::ios::badbit | std::ios::failbit);
        y.exceptions(std::ios::badbit | std::ios::failbit);
    }
    void write(const std::vector<Ort::Value> &values) {
        const auto save = [&](auto &file, size_t index) {
            const auto &value = values[index];
            const auto count = value.GetTensorTypeAndShapeInfo().GetElementCount();
            file.write(reinterpret_cast<const char *>(value.GetTensorData<float>()),
                       count * sizeof(float));
        };
        save(x, input);
        save(y, output);
    }
};

} // namespace

int main(int argc, char **argv) try {
    if (argc < 5)
        throw std::runtime_error("Usage: stack ORT GRAPHS FEATURES NEW_OUTPUT [FEATURE_IDS...]");
    const fs::path graphs = argv[2], features = argv[3], destination = argv[4];
    if (!fs::create_directories(destination))
        throw std::runtime_error("Output must be new");
    b10c::load_ort(argv[1]);
    Ort::Env env{b10c::pool(2), ORT_LOGGING_LEVEL_WARNING, "b11-stack4"};
    Ort::Session capture{env, (graphs / "capture.onnx").c_str(), b10c::options()};
    const b11::Ports base(capture);
    const auto model = graphs / "stack4.onnx";
    const auto optimized = destination / "stack4.ort";
    const double conversion_started = b10c::wall_us();
    {
        auto options = b10c::options();
        options.AddConfigEntry("session.save_model_format", "ORT")
            .SetOptimizedModelFilePath(optimized.c_str());
        Ort::Session export_model{env, model.c_str(), options};
    }
    const double conversion_us = b10c::wall_us() - conversion_started;
    const double start_plain = b10c::wall_us();
    Stack plain(env, model, false);
    const double load_onnx = b10c::wall_us() - start_plain;
    Stack bound(env, model, true);
    const double start_ort = b10c::wall_us();
    Stack ort_format(env, optimized, false);
    const double load_ort = b10c::wall_us() - start_ort;
    std::array<Stack *, 3> arms{&plain, &bound, &ort_format};
    const std::array<const char *, 3> names{"ort_onnx", "ort_preallocated", "ort_format"};
    std::vector<Tap> taps;
    std::ifstream spec(graphs / "taps.txt");
    for (std::string id, x, y; spec >> id >> x >> y;)
        taps.emplace_back(base, destination, id, x, y);
    std::string reused_port;
    std::ifstream(graphs / "b10c-reused-port.txt") >> reused_port;
    const auto reused_index = base.output_index.at(reused_port);
    const auto reused = b10c::binary<float>(features / "b10c-swoosh-l.f32");
    size_t reused_values = 0, reused_differences = 0;
    if (taps.size() != 8 || capture.GetInputCount() != 117 || plain.ports.outputs.size() != 32)
        throw std::runtime_error("Unexpected capture or stack boundary");
    constexpr size_t span = 45 * 80;
    const std::array<int64_t, 3> shape{1, 45, 80};
    std::cout << std::setprecision(9) << "{\"scope\":\"shadow_stream_same_chunk_own_recurrent_cache\","
              << "\"ort_conversion_us\":" << conversion_us << ",\"ort_load_us\":" << load_ort
              << ",\"onnx_load_us\":" << load_onnx << ",\"corpora\":{";
    for (int corpus = 5; corpus < argc; ++corpus) {
        const std::string id = argv[corpus];
        const auto corpus_path = features / (id + ".f32");
        auto pcm = b10c::binary<float>(corpus_path);
        if (pcm.size() % span)
            throw std::runtime_error("Partial Fbank input");
        const auto count = pcm.size() / span;
        const auto warmup = std::min<size_t>(3, count - 1);
        std::array<Measurement, 3> totals;
        for (size_t arm = 0; arm < arms.size(); ++arm) {
            arms[arm]->reset();
            totals[arm].changed.resize(arms[arm]->ports.outputs.size());
        }
        std::vector<Ort::Value> full_state;
        for (size_t port = 0; port < base.inputs.size(); ++port)
            full_state.push_back(b11::empty_tensor(capture.GetInputTypeInfo(port)));
        for (size_t i = 0; i < count; ++i) {
            full_state[0] = Ort::Value::CreateTensor<float>(b11::memory(), pcm.data() + i * span, span,
                                                            shape.data(), shape.size());
            auto full = base.run(capture, full_state);
            for (size_t position = 0; position < arms.size(); ++position) {
                const size_t a = (position + i) % arms.size();
                auto &arm = *arms[a];
                const double cpu = b10c::cpu_us(), wall = b10c::wall_us();
                arm.run(base, full_state, full);
                if (i >= warmup) {
                    totals[a].wall.push_back(b10c::wall_us() - wall);
                    totals[a].cpu.push_back(b10c::cpu_us() - cpu);
                }
                for (size_t p = 0; p < arm.state.size(); ++p) {
                    const auto &expected = full[base.output_index.at(arm.ports.outputs[p])];
                    totals[a].changed[p] += !b11::same(expected, arm.state[p]);
                }
            }
            if (id != "long5") {
                for (auto &tap : taps)
                    tap.write(full);
                const auto &projection = full[reused_index];
                const auto size = projection.GetTensorTypeAndShapeInfo().GetElementCount();
                const auto *data = projection.GetTensorData<float>();
                if (reused_values + size > reused.size())
                    throw std::runtime_error("Earlier activation capture has fewer samples");
                for (size_t j = 0; j < size; ++j)
                    reused_differences +=
                        std::memcmp(data + j, reused.data() + reused_values + j, sizeof(float)) != 0;
                reused_values += size;
            }
            for (size_t index = 1; index < full_state.size(); ++index)
                full_state[index] =
                    std::move(full[base.output_index.at(std::string("new_") + base.inputs[index])]);
        }
        if (corpus != 5)
            std::cout << ',';
        std::cout << '"' << id << "\":{\"chunks\":" << count
                  << ",\"excluded_initial_chunks\":" << warmup << ",\"arms\":{";
        for (size_t a = 0; a < arms.size(); ++a) {
            if (a)
                std::cout << ',';
            std::cout << '"' << names[a] << "\":{\"wall_us\":";
            b11::stats(totals[a].wall);
            std::cout << ",\"cpu_us\":";
            b11::stats(totals[a].cpu);
            std::cout << ",\"different_port_chunks\":{";
            bool comma = false;
            for (size_t p = 0; p < totals[a].changed.size(); ++p) {
                if (!totals[a].changed[p])
                    continue;
                if (comma)
                    std::cout << ',';
                comma = true;
                std::cout << '"' << arms[a]->ports.outputs[p] << "\":" << totals[a].changed[p];
            }
            std::cout << "}}";
        }
        std::cout << "}}";
    }
    if (reused_values != reused.size())
        throw std::runtime_error("Earlier activation capture has extra samples");
    std::cout << "},\"b10c_swoosh_activation_values\":" << reused_values
              << ",\"b10c_swoosh_activation_differences\":" << reused_differences
              << ",\"shared_process_memory\":";
    b11::memory_stats();
    std::cout << "}\n";
    return 0;
} catch (const std::exception &exception) {
    std::cerr << exception.what() << '\n';
    return 1;
}
