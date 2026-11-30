// B6-A: batch 1 고정 Zipformer2 Encoder / Subsampling+Encoder Hailo-8L custom op.
#include <hailo/hailort.hpp>
#include "onnxruntime_c_api.h"
#include <dlfcn.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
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

enum class LayoutKind {
    Direct,       // Already contiguous in Hailo NHWC order (x_in, key, val1, val2, nonlin_attn, fbank)
    Nchw4D,       // [1, C, H, W] <-> [H, W, C] (embed_states)
    Conv3D,       // [1, D, ck] <-> [ck, 1, D] (cached_conv1/2)
    BoolMask,     // ORT bool [1, 128] -> Hailo float NHWC [T, 1, H*LT]
};

struct PortSpec {
    std::string logical_name; // matches ports.txt
    Shape ort_shape;
    LayoutKind layout;
};

struct MaskSpec {
    int T_len = 0;
    int L_len = 0;
    int H = 0;
    int mask_step = 1;
    float mask_val = -20.0f;
};

struct PartitionOp : OrtCustomOp {
    const char *name;
    std::vector<PortSpec> inputs;
    std::vector<PortSpec> outputs;
    MaskSpec mask;
    PartitionOp(const char *n, std::vector<PortSpec> ins, std::vector<PortSpec> outs, MaskSpec m = {})
        : OrtCustomOp{}, name(n), inputs(std::move(ins)), outputs(std::move(outs)), mask(m) {}
};

std::vector<PortSpec> layer_in_caches(int gidx, int L, int D, int H, int ck) {
    return {
        {"cached_key_" + std::to_string(gidx), {L, 1, H * 32}, LayoutKind::Direct},
        {"cached_nonlin_attn_" + std::to_string(gidx), {1, 1, L, (3 * D) / 4}, LayoutKind::Direct},
        {"cached_val1_" + std::to_string(gidx), {L, 1, H * 12}, LayoutKind::Direct},
        {"cached_val2_" + std::to_string(gidx), {L, 1, H * 12}, LayoutKind::Direct},
        {"cached_conv1_" + std::to_string(gidx), {1, D, ck}, LayoutKind::Conv3D},
        {"cached_conv2_" + std::to_string(gidx), {1, D, ck}, LayoutKind::Conv3D},
    };
}

std::vector<PortSpec> layer_out_caches(int gidx, int L, int D, int H, int ck) {
    return {
        {"new_cached_key_" + std::to_string(gidx), {L, 1, H * 32}, LayoutKind::Direct},
        {"new_cached_nonlin_attn_" + std::to_string(gidx), {1, 1, L, (3 * D) / 4}, LayoutKind::Direct},
        {"new_cached_val1_" + std::to_string(gidx), {L, 1, H * 12}, LayoutKind::Direct},
        {"new_cached_val2_" + std::to_string(gidx), {L, 1, H * 12}, LayoutKind::Direct},
        {"new_cached_conv1_" + std::to_string(gidx), {1, D, ck}, LayoutKind::Conv3D},
        {"new_cached_conv2_" + std::to_string(gidx), {1, D, ck}, LayoutKind::Conv3D},
    };
}

PartitionOp make_encoder_op(const char *name, std::vector<int> gidxs, int T_len, int L, int D, int H, int ck, int mstep) {
    std::vector<PortSpec> ins = {
        {"x_in", {T_len, 1, D}, LayoutKind::Direct},
        {"attn_mask", {1, 128}, LayoutKind::BoolMask},
    };
    std::vector<PortSpec> outs = {
        {"x_out", {T_len, 1, D}, LayoutKind::Direct},
    };
    for (int g : gidxs) {
        auto ci = layer_in_caches(g, L, D, H, ck);
        auto co = layer_out_caches(g, L, D, H, ck);
        ins.insert(ins.end(), ci.begin(), ci.end());
        outs.insert(outs.end(), co.begin(), co.end());
    }
    return PartitionOp(name, std::move(ins), std::move(outs), MaskSpec{T_len, L, H, mstep, -20.0f});
}

PartitionOp make_h4_op() {
    std::vector<PortSpec> ins = {
        {"input", {1, 45, 80}, LayoutKind::Direct},
        {"cache", {1, 128, 3, 19}, LayoutKind::Nchw4D},
        {"attn_mask", {1, 128}, LayoutKind::BoolMask},
    };
    std::vector<PortSpec> outs = {
        {"x_out", {16, 1, 192}, LayoutKind::Direct},
        {"carry", {1, 128, 3, 19}, LayoutKind::Nchw4D},
    };
    for (int g : {0, 1}) {
        auto ci = layer_in_caches(g, 128, 192, 4, 15);
        auto co = layer_out_caches(g, 128, 192, 4, 15);
        ins.insert(ins.end(), ci.begin(), ci.end());
        outs.insert(outs.end(), co.begin(), co.end());
    }
    return PartitionOp("h4_a3n_s1", std::move(ins), std::move(outs), MaskSpec{16, 128, 4, 1, -20.0f});
}

std::vector<PartitionOp> &all_ops() {
    static std::vector<PartitionOp> ops = [] {
        std::vector<PartitionOp> v;
        v.emplace_back(
            "a3n",
            std::vector<PortSpec>{{"input", {1, 45, 80}, LayoutKind::Direct},
                                  {"cache", {1, 128, 3, 19}, LayoutKind::Nchw4D}},
            std::vector<PortSpec>{{"normalized", {16, 1, 192}, LayoutKind::Direct},
                                  {"carry", {1, 128, 3, 19}, LayoutKind::Nchw4D}});
        v.push_back(make_encoder_op("s1_l0", {0}, 16, 128, 192, 4, 15, 1));
        v.push_back(make_encoder_op("s1_full", {0, 1}, 16, 128, 192, 4, 15, 1));
        v.push_back(make_encoder_op("s2_full", {2, 3}, 8, 64, 256, 4, 15, 2));
        v.push_back(make_encoder_op("s3_l0", {4}, 4, 32, 512, 8, 7, 4));
        v.push_back(make_encoder_op("s4_l0", {8}, 2, 16, 768, 8, 7, 8));
        v.push_back(make_h4_op());
        for (const char *hn : {"h4_a3n_ffn1", "h4_a3n_a16stem_ffn1"}) {
            v.emplace_back(
                hn,
                std::vector<PortSpec>{{"input", {1, 45, 80}, LayoutKind::Direct},
                                      {"cache", {1, 128, 3, 19}, LayoutKind::Nchw4D}},
                std::vector<PortSpec>{{"normalized", {16, 1, 192}, LayoutKind::Direct},
                                      {"carry", {1, 128, 3, 19}, LayoutKind::Nchw4D},
                                      {"x_ff1_out", {16, 1, 192}, LayoutKind::Direct}});
        }
        v.emplace_back(
            "s3_l0_tail2",
            std::vector<PortSpec>{{"x_orig", {4, 1, 512}, LayoutKind::Direct},
                                  {"x_in", {4, 1, 512}, LayoutKind::Direct},
                                  {"cached_conv2_4", {1, 512, 7}, LayoutKind::Conv3D}},
            std::vector<PortSpec>{{"x_out", {4, 1, 512}, LayoutKind::Direct},
                                  {"new_cached_conv2_4", {1, 512, 7}, LayoutKind::Conv3D}});
        v.emplace_back(
            "s4_l0_tail2",
            std::vector<PortSpec>{{"x_orig", {2, 1, 768}, LayoutKind::Direct},
                                  {"x_in", {2, 1, 768}, LayoutKind::Direct},
                                  {"cached_conv2_8", {1, 768, 7}, LayoutKind::Conv3D}},
            std::vector<PortSpec>{{"x_out", {2, 1, 768}, LayoutKind::Direct},
                                  {"new_cached_conv2_8", {1, 768, 7}, LayoutKind::Conv3D}});
        return v;
    }();
    return ops;
}

void check(OrtStatus *status) {
    if (!status) return;
    std::string msg = api->GetErrorMessage(status);
    api->ReleaseStatus(status);
    throw std::runtime_error(msg);
}

size_t numel(const Shape &dims) {
    size_t n = 1;
    for (auto d : dims) n *= static_cast<size_t>(d);
    return n;
}

bool scheduled() { return std::getenv("EDGE_ASR_B6A_MULTIPLE") != nullptr; }

std::shared_ptr<VDevice> get_device() {
    static std::weak_ptr<VDevice> last;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (auto p = last.lock()) return p;
    hailo_vdevice_params_t params{};
    if (hailo_init_vdevice_params(&params) != HAILO_SUCCESS)
        throw std::runtime_error("VDevice params");
    params.scheduling_algorithm =
        scheduled() ? HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN : HAILO_SCHEDULING_ALGORITHM_NONE;
    std::shared_ptr<VDevice> dev = VDevice::create(params).expect("Hailo VDevice");
    last = dev;
    return dev;
}

struct BoundPort {
    std::string vstream_name;
    PortSpec spec;
    size_t byte_size = 0;
    std::vector<float> staging;
};

struct Operation {
    virtual ~Operation() = default;
    virtual void compute(OrtKernelContext *) = 0;
};

class HailoKernel final : public Operation {
    std::shared_ptr<VDevice> dev;
    std::shared_ptr<ConfiguredNetworkGroup> group;
    std::unique_ptr<ActivatedNetworkGroup> active;
    std::unique_ptr<InferVStreams> pipe;
    std::vector<BoundPort> ins;
    std::vector<BoundPort> outs;
    MaskSpec mask;

  public:
    explicit HailoKernel(const PartitionOp &op) : dev(get_device()), mask(op.mask) {
        const char *dir = std::getenv("EDGE_ASR_B6A_ASSETS");
        if (!dir) throw std::runtime_error("EDGE_ASR_B6A_ASSETS required");
        std::filesystem::path base(dir);
        auto hef_path = base / (std::string(op.name) + ".hef");
        auto ports_path = base / (std::string(op.name) + ".ports.txt");

        std::map<std::string, std::string> in_vmap, out_vmap;
        std::ifstream pf(ports_path);
        if (!pf) throw std::runtime_error("Missing ports file: " + ports_path.string());
        std::string kind, logical, vname;
        while (pf >> kind >> logical >> vname) {
            if (kind == "IN") in_vmap[logical] = vname;
            else if (kind == "OUT") out_vmap[logical] = vname;
        }

        auto hef = Hef::create(hef_path.string()).expect("HEF");
        auto groups = dev->configure(hef, dev->create_configure_params(hef).expect("cfg")).expect("group");
        if (groups.size() != 1) throw std::runtime_error("single network group required");
        group = groups.front();

        auto in_p = group->make_input_vstream_params(false, HAILO_FORMAT_TYPE_FLOAT32, 10000, 2).expect("in params");
        auto out_p = group->make_output_vstream_params(false, HAILO_FORMAT_TYPE_FLOAT32, 10000, 2).expect("out params");
        for (auto &kv : in_p) kv.second.user_buffer_format.order = HAILO_FORMAT_ORDER_NHWC;
        for (auto &kv : out_p) kv.second.user_buffer_format.order = HAILO_FORMAT_ORDER_NHWC;

        pipe = std::make_unique<InferVStreams>(InferVStreams::create(*group, in_p, out_p).expect("VStreams"));

        std::map<std::string, size_t> in_fsz, out_fsz;
        for (const auto &vs : pipe->get_input_vstreams()) in_fsz[vs.get().name()] = vs.get().get_frame_size();
        for (const auto &vs : pipe->get_output_vstreams()) out_fsz[vs.get().name()] = vs.get().get_frame_size();

        for (const auto &ps : op.inputs) {
            auto it = in_vmap.find(ps.logical_name);
            if (it == in_vmap.end())
                throw std::runtime_error("Missing IN port mapping for " + ps.logical_name);
            auto fit = in_fsz.find(it->second);
            if (fit == in_fsz.end())
                throw std::runtime_error("HEF missing input vstream " + it->second);
            BoundPort bp{it->second, ps, fit->second, {}};
            if (ps.layout == LayoutKind::BoolMask) {
                size_t expected = static_cast<size_t>(mask.T_len) * mask.H * (mask.L_len + mask.T_len);
                if (bp.byte_size != expected * sizeof(float))
                    throw std::runtime_error("Mask vstream size mismatch for " + std::string(op.name));
                bp.staging.resize(expected);
            } else {
                if (bp.byte_size != numel(ps.ort_shape) * sizeof(float))
                    throw std::runtime_error("Input frame size mismatch for " + ps.logical_name);
                if (ps.layout != LayoutKind::Direct) bp.staging.resize(numel(ps.ort_shape));
            }
            ins.push_back(std::move(bp));
        }

        for (const auto &ps : op.outputs) {
            auto it = out_vmap.find(ps.logical_name);
            if (it == out_vmap.end())
                throw std::runtime_error("Missing OUT port mapping for " + ps.logical_name);
            auto fit = out_fsz.find(it->second);
            if (fit == out_fsz.end())
                throw std::runtime_error("HEF missing output vstream " + it->second);
            BoundPort bp{it->second, ps, fit->second, {}};
            if (bp.byte_size != numel(ps.ort_shape) * sizeof(float))
                throw std::runtime_error("Output frame size mismatch for " + ps.logical_name);
            if (ps.layout != LayoutKind::Direct) bp.staging.resize(numel(ps.ort_shape));
            outs.push_back(std::move(bp));
        }

        if (!scheduled()) active = group->activate().expect("activate");
        std::fprintf(stderr, "B6A Hailo loaded %s (%zu ins, %zu outs)\n", op.name, ins.size(), outs.size());
    }

    void compute(OrtKernelContext *ctx) override {
        std::map<std::string, MemoryView> in_views, out_views;
        std::vector<float *> out_ptrs(outs.size(), nullptr);

        for (size_t i = 0; i < ins.size(); ++i) {
            auto &bp = ins[i];
            const OrtValue *v = nullptr;
            check(api->KernelContext_GetInput(ctx, i, &v));
            const void *ptr = nullptr;
            check(api->GetTensorData(v, &ptr));

            if (bp.spec.layout == LayoutKind::Direct) {
                in_views.emplace(bp.vstream_name, MemoryView(const_cast<void *>(ptr), bp.byte_size));
            } else if (bp.spec.layout == LayoutKind::BoolMask) {
                const bool *mb = static_cast<const bool *>(ptr);
                const int LT = mask.L_len + mask.T_len;
                const int row_len = mask.H * LT;
                // Build single row [H * LT], then replicate T_len times
                float *dst = bp.staging.data();
                for (int j = 0; j < LT; ++j) {
                    int idx144 = j * mask.mask_step;
                    bool is_masked = (idx144 < 128) ? mb[idx144] : false;
                    float val = is_masked ? mask.mask_val : 0.0f;
                    for (int h = 0; h < mask.H; ++h) dst[h * LT + j] = val;
                }
                for (int t = 1; t < mask.T_len; ++t) {
                    std::memcpy(dst + t * row_len, dst, static_cast<size_t>(row_len) * sizeof(float));
                }
                in_views.emplace(bp.vstream_name, MemoryView(dst, bp.byte_size));
            } else if (bp.spec.layout == LayoutKind::Conv3D) {
                // [1, D, ck] -> [ck, 1, D]
                const float *src = static_cast<const float *>(ptr);
                const size_t D = static_cast<size_t>(bp.spec.ort_shape[1]);
                const size_t ck = static_cast<size_t>(bp.spec.ort_shape[2]);
                float *dst = bp.staging.data();
                for (size_t t = 0; t < ck; ++t)
                    for (size_t c = 0; c < D; ++c) dst[t * D + c] = src[c * ck + t];
                in_views.emplace(bp.vstream_name, MemoryView(dst, bp.byte_size));
            } else {
                // Nchw4D: [1, C, H, W] -> [H, W, C]
                const float *src = static_cast<const float *>(ptr);
                const size_t C = static_cast<size_t>(bp.spec.ort_shape[1]);
                const size_t P = static_cast<size_t>(bp.spec.ort_shape[2] * bp.spec.ort_shape[3]);
                float *dst = bp.staging.data();
                for (size_t p = 0; p < P; ++p)
                    for (size_t c = 0; c < C; ++c) dst[p * C + c] = src[c * P + p];
                in_views.emplace(bp.vstream_name, MemoryView(dst, bp.byte_size));
            }
        }

        for (size_t i = 0; i < outs.size(); ++i) {
            auto &bp = outs[i];
            OrtValue *v = nullptr;
            check(api->KernelContext_GetOutput(ctx, i, bp.spec.ort_shape.data(), bp.spec.ort_shape.size(), &v));
            void *data = nullptr;
            check(api->GetTensorMutableData(v, &data));
            out_ptrs[i] = static_cast<float *>(data);
            void *target = (bp.spec.layout == LayoutKind::Direct) ? data : static_cast<void *>(bp.staging.data());
            out_views.emplace(bp.vstream_name, MemoryView(target, bp.byte_size));
        }

        auto st = pipe->infer(in_views, out_views, 1);
        if (st != HAILO_SUCCESS) throw std::runtime_error("Hailo infer failed: " + std::to_string(st));

        for (size_t i = 0; i < outs.size(); ++i) {
            auto &bp = outs[i];
            if (bp.spec.layout == LayoutKind::Direct) continue;
            float *dst = out_ptrs[i];
            const float *src = bp.staging.data();
            if (bp.spec.layout == LayoutKind::Conv3D) {
                const size_t D = static_cast<size_t>(bp.spec.ort_shape[1]);
                const size_t ck = static_cast<size_t>(bp.spec.ort_shape[2]);
                for (size_t t = 0; t < ck; ++t)
                    for (size_t c = 0; c < D; ++c) dst[c * ck + t] = src[t * D + c];
            } else {
                const size_t C = static_cast<size_t>(bp.spec.ort_shape[1]);
                const size_t P = static_cast<size_t>(bp.spec.ort_shape[2] * bp.spec.ort_shape[3]);
                for (size_t p = 0; p < P; ++p)
                    for (size_t c = 0; c < C; ++c) dst[c * P + p] = src[p * C + c];
            }
        }
    }
};

OrtStatus *ORT_API_CALL create_session_options(OrtSessionOptions **result) noexcept {
    auto *status = api->CreateSessionOptions(result);
    if (status) return status;
    status = api->AddCustomOpDomain(*result, domain);
    if (status) {
        api->ReleaseSessionOptions(*result);
        *result = nullptr;
    }
    return status;
}

void initialize() {
    const char *path = std::getenv("EDGE_ASR_ORT_LIBRARY");
    if (!path) throw std::runtime_error("EDGE_ASR_ORT_LIBRARY required");
    auto lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    auto get = lib ? reinterpret_cast<const OrtApiBase *(*)()>(dlsym(lib, "OrtGetApiBase")) : nullptr;
    if (!get) throw std::runtime_error("ORT library unavailable");
    original = get();
    if (std::strcmp(original->GetVersionString(), "1.28.2") != 0)
        throw std::runtime_error("ORT 1.28.2 required");
    api = original->GetApi(ORT_API_VERSION);
    if (!api) throw std::runtime_error("ORT API 28 required");
    check(api->CreateCustomOpDomain("edge_asr.b6a", &domain));

    for (auto &op : all_ops()) {
        op.version = ORT_API_VERSION;
        op.GetName = [](const OrtCustomOp *self) { return static_cast<const PartitionOp *>(self)->name; };
        op.GetExecutionProviderType = [](const OrtCustomOp *) -> const char * { return nullptr; };
        op.GetInputTypeCount = [](const OrtCustomOp *self) {
            return static_cast<const PartitionOp *>(self)->inputs.size();
        };
        op.GetOutputTypeCount = [](const OrtCustomOp *self) {
            return static_cast<const PartitionOp *>(self)->outputs.size();
        };
        op.GetInputType = [](const OrtCustomOp *self, size_t idx) {
            const auto &ps = static_cast<const PartitionOp *>(self)->inputs[idx];
            return ps.layout == LayoutKind::BoolMask ? ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL
                                                     : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        };
        op.GetOutputType = [](const OrtCustomOp *, size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
        op.GetInputCharacteristic = op.GetOutputCharacteristic = [](const OrtCustomOp *, size_t) {
            return INPUT_OUTPUT_REQUIRED;
        };
        op.GetInputMemoryType = [](const OrtCustomOp *, size_t) { return OrtMemTypeDefault; };
        op.GetStartVersion = [](const OrtCustomOp *) { return 1; };
        op.GetEndVersion = [](const OrtCustomOp *) { return 1; };
        op.CreateKernelV2 = [](const OrtCustomOp *self, const OrtApi *, const OrtKernelInfo *, void **out) -> OrtStatus * {
            try {
                const auto &op_ref = *static_cast<const PartitionOp *>(self);
                *out = static_cast<Operation *>(new HailoKernel(op_ref));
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
    wrapped.CreateSessionOptions = create_session_options;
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
        std::fprintf(stderr, "B6A initialization: %s\n", e.what());
        std::abort();
    }
}
