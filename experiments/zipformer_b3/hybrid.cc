// B3의 batch 1 고정 파티션만 등록한다. sherpa-onnx의 나머지 세션은 원래 ORT에서 실행한다.
#include <hailo/hailort.hpp>
#include "onnxruntime_c_api.h"
#include <dlfcn.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace hailort;
using Shape = std::vector<int64_t>;
const OrtApi *api;
const OrtApiBase *original;
OrtApi wrapped;
OrtApiBase entry;
OrtCustomOpDomain *domain;
std::once_flag initialized;
struct Ports : OrtCustomOp {
    const char *partition;
    std::vector<Shape> inputs, outputs;
    Ports(const char *name, std::vector<Shape> in, std::vector<Shape> out)
        : OrtCustomOp{}, partition(name), inputs(std::move(in)), outputs(std::move(out)) {}
};
const Shape feature{1, 45, 80}, cache{1, 128, 3, 19}, encoded{16, 1, 192}, stem{1, 128, 19, 19};
Ports operators[] = {{"a2", {feature}, {stem}},
                     {"a3n", {feature, cache}, {encoded, cache}},
                     {"a3p", {feature, cache}, {{1, 16, 192}, cache}},
                     {"bs", {encoded}, {encoded}},
                     {"bc", {{2, 1, 768}}, {{2, 1, 768}}}};
void check(OrtStatus *status) {
    if (!status)
        return;
    std::string message = api->GetErrorMessage(status);
    api->ReleaseStatus(status);
    throw std::runtime_error(message);
}
size_t elements(const Shape &dims) {
    size_t result = 1;
    for (auto d : dims)
        result *= d;
    return result;
}
bool scheduled() { return std::getenv("EDGE_ASR_B3_MULTIPLE") != nullptr; }
std::shared_ptr<VDevice> device() {
    static std::weak_ptr<VDevice> last;
    static std::mutex mutex;
    std::lock_guard<std::mutex> guard(mutex);
    if (auto found = last.lock())
        return found;
    hailo_vdevice_params_t params{};
    if (hailo_init_vdevice_params(&params) != HAILO_SUCCESS)
        throw std::runtime_error("VDevice parameters");
    params.scheduling_algorithm =
        scheduled() ? HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN : HAILO_SCHEDULING_ALGORITHM_NONE;
    std::shared_ptr<VDevice> value = VDevice::create(params).expect("Hailo VDevice");
    last = value;
    return value;
}
struct Port {
    std::string name;
    Shape shape;
    std::vector<float> staging;
    Port(const std::string &n, const Shape &s) : name(n), shape(s) {
        if (s.size() == 4)
            staging.resize(elements(s));
    }
    float *layout(float *src, bool to_device) {
        if (staging.empty())
            return src;
        const size_t channels = shape[1], pixels = shape[2] * shape[3];
        for (size_t p = 0; p < pixels; ++p)
            for (size_t c = 0; c < channels; ++c) {
                if (to_device)
                    staging[p * channels + c] = src[c * pixels + p];
                else
                    src[c * pixels + p] = staging[p * channels + c];
            }
        return staging.data();
    }
};
struct Operation {
    virtual ~Operation() = default;
    virtual void compute(OrtKernelContext *) = 0;
};
// 같은 경계를 B0의 원래 INT8 노드로 별도 ORT 세션에서 실행하는 분할 대조.
class CpuSubsampling final : public Operation {
    std::unique_ptr<OrtEnv, decltype(api->ReleaseEnv)> env{nullptr, api->ReleaseEnv};
    std::unique_ptr<OrtSession, decltype(api->ReleaseSession)> session{nullptr,
                                                                       api->ReleaseSession};

  public:
    explicit CpuSubsampling(const Ports &op) {
        if (std::string(op.partition) != "a3n")
            throw std::runtime_error("split control supports a3n");
        const char *dir = std::getenv("EDGE_ASR_B3_ASSETS");
        if (!dir)
            throw std::runtime_error("missing B3 assets");
        OrtEnv *env_ptr = nullptr;
        check(api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "b3-split", &env_ptr));
        env.reset(env_ptr);
        OrtSessionOptions *opts = nullptr;
        check(api->CreateSessionOptions(&opts));
        std::unique_ptr<OrtSessionOptions, decltype(api->ReleaseSessionOptions)> guard(
            opts, api->ReleaseSessionOptions);
        check(api->SetIntraOpNumThreads(opts, 2));
        check(api->SetInterOpNumThreads(opts, 1));
        OrtSession *s = nullptr;
        auto file = std::filesystem::path(dir) / "a3-b0.onnx";
        check(api->CreateSession(env.get(), file.c_str(), opts, &s));
        session.reset(s);
        std::fprintf(stderr, "B3 split CPU loaded a3n\n");
    }
    void compute(OrtKernelContext *ctx) override {
        const char *input_names[] = {"x", "embed_states"};
        const char *output_names[] = {"/Slice_3_output_0", "new_embed_states"};
        const OrtValue *inputs[2]{};
        OrtValue *outputs[2]{};
        const Shape *shapes[] = {&encoded, &cache};
        for (size_t i = 0; i < 2; ++i) {
            check(api->KernelContext_GetInput(ctx, i, &inputs[i]));
            check(api->KernelContext_GetOutput(ctx, i, shapes[i]->data(), shapes[i]->size(),
                                               &outputs[i]));
        }
        check(api->Run(session.get(), nullptr, input_names, inputs, 2, output_names, 2, outputs));
    }
};
class Kernel final : public Operation {
    std::shared_ptr<VDevice> dev;
    std::shared_ptr<ConfiguredNetworkGroup> group;
    std::unique_ptr<ActivatedNetworkGroup> active;
    std::unique_ptr<InferVStreams> pipe;
    std::vector<Port> inputs, outputs;

    template <class Streams>
    static std::vector<Port> ports(const Streams &streams, const std::vector<Shape> &shapes) {
        std::vector<Port> ports;
        if (streams.size() != shapes.size())
            throw std::runtime_error("HEF port count mismatch");
        for (const auto &s : shapes) {
            auto it = std::find_if(streams.begin(), streams.end(), [&](const auto &stream) {
                const auto &info = stream.get().get_info();
                const auto frame = info.shape;
                // ORT 배치는 1이다. FFN은 [T,1,C], 특징은 [1,45,80]으로 들어온다.
                const bool shape_match =
                    s == feature ? frame.height == 45 && frame.width == 80 && frame.features == 1
                    : s.size() == 4
                        ? frame.height == s[2] && frame.width == s[3] && frame.features == s[1]
                        : frame.height == s[0] * s[1] && frame.width == 1 && frame.features == s[2];
                return shape_match && stream.get().get_frame_size() == elements(s) * sizeof(float);
            });
            if (it == streams.end())
                throw std::runtime_error("HEF frame size mismatch");
            ports.emplace_back(it->get().name(), s);
        }
        return ports;
    }

  public:
    explicit Kernel(const Ports &op) : dev(device()) {
        const char *dir = std::getenv("EDGE_ASR_B3_ASSETS");
        if (!dir)
            throw std::runtime_error("EDGE_ASR_B3_ASSETS required");
        auto hef = Hef::create(
                       (std::filesystem::path(dir) / (std::string(op.partition) + ".hef")).string())
                       .expect("HEF");
        auto groups = dev->configure(hef, dev->create_configure_params(hef).expect("configuration"))
                          .expect("network group");
        if (groups.size() != 1)
            throw std::runtime_error("one network group required");
        group = groups.front();
        auto in = group->make_input_vstream_params(false, HAILO_FORMAT_TYPE_FLOAT32, 10000, 2)
                      .expect("inputs");
        auto out = group->make_output_vstream_params(false, HAILO_FORMAT_TYPE_FLOAT32, 10000, 2)
                       .expect("outputs");
        for (auto &item : in)
            item.second.user_buffer_format.order = HAILO_FORMAT_ORDER_NHWC;
        for (auto &item : out)
            item.second.user_buffer_format.order = HAILO_FORMAT_ORDER_NHWC;
        pipe = std::make_unique<InferVStreams>(
            InferVStreams::create(*group, in, out).expect("VStreams"));
        inputs = ports(pipe->get_input_vstreams(), op.inputs);
        outputs = ports(pipe->get_output_vstreams(), op.outputs);
        if (!scheduled())
            active = group->activate().expect("activate group");
        std::fprintf(stderr, "B3 Hailo loaded %s\n", op.partition);
    }
    void compute(OrtKernelContext *context) {
        std::map<std::string, MemoryView> in, out;
        std::vector<float *> destinations;
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto &p = inputs[i];
            const OrtValue *v = nullptr;
            check(api->KernelContext_GetInput(context, i, &v));
            OrtTensorTypeAndShapeInfo *info = nullptr;
            check(api->GetTensorTypeAndShape(v, &info));
            std::unique_ptr<OrtTensorTypeAndShapeInfo, decltype(api->ReleaseTensorTypeAndShapeInfo)>
                guard(info, api->ReleaseTensorTypeAndShapeInfo);
            size_t rank = 0;
            check(api->GetDimensionsCount(info, &rank));
            Shape dims(rank);
            check(api->GetDimensions(info, dims.data(), rank));
            if (dims != p.shape)
                throw std::runtime_error("B3 fixed input shape mismatch");
            const void *ptr = nullptr;
            check(api->GetTensorData(v, &ptr));
            in.emplace(
                p.name,
                MemoryView(p.layout(const_cast<float *>(static_cast<const float *>(ptr)), true),
                           elements(dims) * sizeof(float)));
        }
        for (size_t i = 0; i < outputs.size(); ++i) {
            auto &p = outputs[i];
            OrtValue *v = nullptr;
            check(api->KernelContext_GetOutput(context, i, p.shape.data(), p.shape.size(), &v));
            void *data = nullptr;
            check(api->GetTensorMutableData(v, &data));
            destinations.push_back(static_cast<float *>(data));
            out.emplace(p.name, MemoryView(p.staging.empty() ? data : p.staging.data(),
                                           elements(p.shape) * sizeof(float)));
        }
        auto status = pipe->infer(in, out, 1);
        if (status != HAILO_SUCCESS)
            throw std::runtime_error("Hailo infer " + std::to_string(status));
        for (size_t i = 0; i < outputs.size(); ++i)
            outputs[i].layout(destinations[i], false);
    }
};
OrtStatus *ORT_API_CALL options(OrtSessionOptions **result) noexcept {
    auto *status = api->CreateSessionOptions(result);
    if (status)
        return status;
    status = api->AddCustomOpDomain(*result, domain);
    if (status) {
        api->ReleaseSessionOptions(*result);
        *result = nullptr;
    }
    return status;
}
void initialize() {
    const char *path = std::getenv("EDGE_ASR_ORT_LIBRARY");
    if (!path)
        throw std::runtime_error("EDGE_ASR_ORT_LIBRARY required");
    auto library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    auto get = library ? reinterpret_cast<const OrtApiBase *(*)()>(dlsym(library, "OrtGetApiBase"))
                       : nullptr;
    if (!get)
        throw std::runtime_error("ORT library unavailable");
    original = get();
    if (std::strcmp(original->GetVersionString(), "1.28.2") != 0)
        throw std::runtime_error("ORT 1.28.2 required");
    api = original->GetApi(ORT_API_VERSION);
    if (!api)
        throw std::runtime_error("ORT API 28 required");
    check(api->CreateCustomOpDomain("edge_asr.b3", &domain));
    for (auto &op : operators) {
        op.version = ORT_API_VERSION;
        op.GetName = [](const OrtCustomOp *self) {
            return static_cast<const Ports *>(self)->partition;
        };
        op.GetExecutionProviderType = [](const OrtCustomOp *) -> const char * { return nullptr; };
        op.GetInputType = op.GetOutputType = [](const OrtCustomOp *, size_t) {
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        };
        op.GetInputTypeCount = [](const OrtCustomOp *self) {
            return static_cast<const Ports *>(self)->inputs.size();
        };
        op.GetOutputTypeCount = [](const OrtCustomOp *self) {
            return static_cast<const Ports *>(self)->outputs.size();
        };
        op.GetInputCharacteristic = op.GetOutputCharacteristic = [](const OrtCustomOp *, size_t) {
            return INPUT_OUTPUT_REQUIRED;
        };
        op.GetInputMemoryType = [](const OrtCustomOp *, size_t) { return OrtMemTypeDefault; };
        op.GetStartVersion = [](const OrtCustomOp *) { return 1; };
        op.GetEndVersion = [](const OrtCustomOp *) { return 1; };
        op.CreateKernelV2 = [](const OrtCustomOp *self, const OrtApi *, const OrtKernelInfo *,
                               void **out) -> OrtStatus * {
            try {
                const auto &op = *static_cast<const Ports *>(self);
                if (std::getenv("EDGE_ASR_B3_SPLIT_CPU"))
                    *out = static_cast<Operation *>(new CpuSubsampling(op));
                else
                    *out = static_cast<Operation *>(new Kernel(op));
                return nullptr;
            } catch (const std::exception &e) {
                return api->CreateStatus(ORT_FAIL, e.what());
            }
        };
        op.KernelDestroy = [](void *k) { delete static_cast<Operation *>(k); };
        op.KernelComputeV2 = [](void *k, OrtKernelContext *ctx) -> OrtStatus * {
            try {
                static_cast<Operation *>(k)->compute(ctx);
                return nullptr;
            } catch (const std::exception &e) {
                return api->CreateStatus(ORT_FAIL, e.what());
            }
        };
        check(api->CustomOpDomain_Add(domain, &op));
    }
    wrapped = *api;
    wrapped.CreateSessionOptions = options;
    entry.GetApi = [](uint32_t version) noexcept -> const OrtApi * {
        return original->GetApi(version) ? &wrapped : nullptr;
    };
    entry.GetVersionString = original->GetVersionString;
}
} // namespace
extern "C" ORT_EXPORT const OrtApiBase *ORT_API_CALL OrtGetApiBase() noexcept {
    try {
        std::call_once(initialized, initialize);
        return &entry;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "B3 initialization: %s\n", e.what());
        std::abort();
    }
}
