#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"

#include "kernels.h"

#include <algorithm>
#include <array>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace {

const OrtValue *constant(const OrtApi &api, const OrtKernelInfo *info, size_t index) {
    const OrtValue *value = nullptr;
    int available = 0;
    Ort::ThrowOnError(api.KernelInfoGetConstantInput_tensor(info, index, &available, &value));
    if (!available || !value)
        throw std::invalid_argument("Zipformer Q2 expects constant weights");
    return value;
}

class Q2 {
  public:
    Q2(const OrtApi &api, const OrtKernelInfo *info) : api_(api) {
        const Ort::ConstValue weight{constant(api, info, 1)};
        const auto dims = weight.GetTensorTypeAndShapeInfo().GetShape();
        if (dims.size() != 2 || dims[0] <= 0 || dims[1] <= 0) {
            throw std::invalid_argument("Zipformer Q2 requires [K,N] weights");
        }
        const Ort::ConstValue scale{constant(api, info, 2)};
        const Ort::ConstValue zero{constant(api, info, 3)};
        const Ort::ConstValue bias{constant(api, info, 4)};
        if (scale.GetTensorTypeAndShapeInfo().GetElementCount() != 1 ||
            zero.GetTensorTypeAndShapeInfo().GetElementCount() != 1 ||
            *zero.GetTensorData<int8_t>() != 0 ||
            bias.GetTensorTypeAndShapeInfo().GetElementCount() != static_cast<size_t>(dims[1])) {
            throw std::invalid_argument(
                "Zipformer Q2 expects scalar scale, weight zero 0 and N bias");
        }
        weights_ = std::make_unique<b10c::PackedWeights>(weight.GetTensorData<int8_t>(),
                                                         static_cast<size_t>(dims[0]),
                                                         static_cast<size_t>(dims[1]));
        scale_ = *scale.GetTensorData<float>();
        const auto *b = bias.GetTensorData<float>();
        bias_.assign(b, b + dims[1]);
        const char *constraints[]{"T1", "T2"};
        const ONNXTensorElementDataType types[]{ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                                ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8};
        fallback_ = Ort::Op::Create(info, "DynamicQuantizeMatMul", "com.microsoft", 1, constraints,
                                    types, 2, nullptr, 0, 5, 1);
    }

    OrtStatusPtr ComputeV2(OrtKernelContext *raw) noexcept {
        try {
            Ort::KernelContext context{raw};
            const auto a = context.GetInput(0);
            auto dims = a.GetTensorTypeAndShapeInfo().GetShape();
            const size_t k = weights_->k(), n = weights_->n();
            if (dims.empty() || dims.back() != static_cast<int64_t>(k))
                return api_.CreateStatus(ORT_INVALID_ARGUMENT, "Zipformer Q2 received incorrect K");
            const bool eligible = dims.size() == 3 && dims[0] == 2 && dims[1] == 1;
            dims.back() = static_cast<int64_t>(n);
            auto output = context.GetOutput(0, dims);
            std::array<int8_t, 2 * b10c::maximum_k> rows;
            const auto q = eligible ? b10c::quantize(a.GetTensorData<float>(), k, rows.data())
                                    : b10c::QuantizedRows{0, 0, false};
            if (!q.finite) {
                std::array<const OrtValue *, 5> inputs;
                for (size_t i = 0; i < inputs.size(); ++i)
                    inputs[i] = context.GetInput(i);
                OrtValue *out[] = {output};
                fallback_.Invoke(raw, inputs.data(), inputs.size(), out, 1);
                return nullptr;
            }
            auto *value = output.GetTensorMutableData<float>();
            const size_t middle = (n / b10c::channels / 2) * b10c::channels;
            struct Work {
                Q2 *self;
                const int8_t *rows;
                int32_t zero;
                float factor;
                float *result;
                size_t middle, end;
            } work{this, rows.data(), q.zero, q.scale * scale_, value, middle, n};
            return api_.KernelContext_ParallelFor(
                raw,
                [](void *raw_work, size_t index) {
                    const auto &w = *static_cast<Work *>(raw_work);
                    const auto first = index == 0 ? 0 : w.middle;
                    const auto last = index == 0 ? w.middle : w.end;
                    w.self->weights_->multiply(w.rows, w.zero, w.factor, w.self->bias_.data(),
                                               first, last, w.result);
                },
                2, 2, &work);
        } catch (const std::exception &e) {
            return api_.CreateStatus(ORT_FAIL, e.what());
        }
    }

  private:
    const OrtApi &api_;
    std::unique_ptr<b10c::PackedWeights> weights_;
    std::vector<float> bias_;
    float scale_;
    Ort::Op fallback_{nullptr};
};

class Swoosh {
  public:
    Swoosh(const OrtApi &api, const OrtKernelInfo *info) : api_(api) {
        const Ort::ConstKernelInfo attrs(info);
        shift_ = attrs.GetAttribute<float>("shift");
        offset_ = attrs.GetAttribute<float>("offset");
    }

    OrtStatusPtr ComputeV2(OrtKernelContext *raw) noexcept {
        try {
            Ort::KernelContext context{raw};
            const auto x = context.GetInput(0);
            const auto info = x.GetTensorTypeAndShapeInfo();
            auto out = context.GetOutput(0, info.GetShape());
            b10c::swoosh(x.GetTensorData<float>(), info.GetElementCount(), shift_, offset_,
                         out.GetTensorMutableData<float>());
            return nullptr;
        } catch (const std::exception &e) {
            return api_.CreateStatus(ORT_FAIL, e.what());
        }
    }

  private:
    const OrtApi &api_;
    float shift_, offset_;
};

template <typename Kernel> struct Op : Ort::CustomOpBase<Op<Kernel>, Kernel, true> {
    Op(const char *name, std::initializer_list<ONNXTensorElementDataType> inputs)
        : name(name), inputs(inputs) {}

    OrtStatusPtr CreateKernelV2(const OrtApi &api, const OrtKernelInfo *info, void **out) const {
        try {
            *out = new Kernel(api, info);
            return nullptr;
        } catch (const std::exception &e) {
            return api.CreateStatus(ORT_FAIL, e.what());
        }
    }
    const char *GetName() const { return name; }
    size_t GetInputTypeCount() const { return inputs.size(); }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t index) const { return inputs[index]; }
    ONNXTensorElementDataType GetOutputType(size_t) const {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    }

    const char *name;
    const std::vector<ONNXTensorElementDataType> inputs;
};

} // namespace

extern "C" __attribute__((visibility("default"))) OrtStatus *ORT_API_CALL
RegisterCustomOps(OrtSessionOptions *options, const OrtApiBase *base) noexcept {
    const auto *api = base->GetApi(ORT_API_VERSION);
    if (!api)
        return base->GetApi(1)->CreateStatus(ORT_FAIL, "B10-C requires ORT API 28");
    try {
        static std::once_flag initialized;
        std::call_once(initialized, [api] { Ort::InitApi(api); });
        constexpr auto f32 = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        constexpr auto i8 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
        static const Op<Q2> q2{"ZipformerQ2", {f32, i8, f32, i8, f32}};
        static const Op<Swoosh> swoosh{"Swoosh", {f32}};
        static Ort::CustomOpDomain domain = [] {
            Ort::CustomOpDomain result{"edge_asr.b10c"};
            result.Add(&q2);
            result.Add(&swoosh);
            return result;
        }();
        return api->AddCustomOpDomain(options, domain);
    } catch (const std::exception &e) {
        return api->CreateStatus(ORT_FAIL, e.what());
    }
}
