#include "kernels.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace b10c {

QuantizedRows quantize(const float *input, size_t k, int8_t *rows) {
    const size_t count = 2 * k;
    float lo = 0, hi = 0;
    size_t at = 0;
#ifdef __aarch64__
    float32x4_t low = vdupq_n_f32(0), high = low;
    for (; at + 4 <= count; at += 4) {
        const auto x = vld1q_f32(input + at);
        low = vminq_f32(low, x);
        high = vmaxq_f32(high, x);
    }
    lo = vminvq_f32(low);
    hi = vmaxvq_f32(high);
#endif
    for (; at < count; ++at) {
        if (!std::isfinite(input[at]))
            return {1, 0, false};
        lo = std::min(lo, input[at]);
        hi = std::max(hi, input[at]);
    }
    const float scale = hi == lo ? 1.0f : (hi - lo) / 255.0f;
    if (!std::isfinite(scale) || scale <= 0)
        return {1, 0, false};
    const int32_t zero = static_cast<int32_t>(std::nearbyint(-lo / scale));
    at = 0;
#ifdef __aarch64__
    const auto center = vdupq_n_s32(zero - 128);
    const auto divisor = vdupq_n_f32(scale);
    const auto narrow = [divisor, center](const float *values) {
        const auto part = [divisor, center](const float *x) {
            return vqmovn_s32(vaddq_s32(vcvtnq_s32_f32(vdivq_f32(vld1q_f32(x), divisor)), center));
        };
        return vcombine_s8(vqmovn_s16(vcombine_s16(part(values), part(values + 4))),
                           vqmovn_s16(vcombine_s16(part(values + 8), part(values + 12))));
    };
    for (; at + 16 <= k; at += 16) {
        const int32x4x2_t pair{{vreinterpretq_s32_s8(narrow(input + at)),
                                vreinterpretq_s32_s8(narrow(input + k + at))}};
        vst1q_s8(rows + 2 * at, vreinterpretq_s8_s32(vzip1q_s32(pair.val[0], pair.val[1])));
        vst1q_s8(rows + 2 * at + 16, vreinterpretq_s8_s32(vzip2q_s32(pair.val[0], pair.val[1])));
    }
#endif
    for (size_t row = 0; row < 2; ++row) {
        for (size_t i = at; i < k; ++i) {
            const auto q = static_cast<int32_t>(std::nearbyint(input[row * k + i] / scale));
            rows[packed_activation_index(row, i)] =
                static_cast<int8_t>(std::clamp(q + zero - 128, -128, 127));
        }
    }
    return {scale, zero, true};
}

PackedWeights::PackedWeights(const int8_t *matrix, size_t k, size_t n)
    : k_(k), n_(n), weights_(k * n), sums_(n) {
    if (k == 0 || k > maximum_k || k % 4 != 0 || n == 0 || n % channels != 0) {
        throw std::invalid_argument("Unsupported packed INT8 matrix shape");
    }
    for (size_t channel = 0; channel < n; channel += channels) {
        auto *packed = weights_.data() + channel * k;
        for (size_t depth = 0; depth < k; depth += 4) {
            for (size_t j = channel; j < channel + channels; ++j) {
                for (size_t i = depth; i < depth + 4; ++i) {
                    const auto value = matrix[i * n + j];
                    *packed++ = value;
                    sums_[j] += value;
                }
            }
        }
    }
}

void PackedWeights::multiply(const int8_t *rows, int32_t zero, float factor, const float *bias,
                             size_t first, size_t last, float *output, int32_t *exact) const {
    const int32_t correction = 128 - zero;
    for (size_t column = first; column < last; column += channels) {
        const auto *packed = weights_.data() + column * k_;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        constexpr size_t vectors = channels / 4;
        int32x4_t a[vectors], b[vectors];
        for (size_t j = 0; j < vectors; ++j) {
            a[j] = vmulq_n_s32(vld1q_s32(sums_.data() + column + j * 4), correction);
            b[j] = a[j];
        }
        for (size_t depth = 0; depth < k_; depth += 4, packed += channels * 4) {
            const auto pair = vld1_s8(rows + 2 * depth);
            for (size_t j = 0; j < vectors; ++j) {
                const auto weights = vld1q_s8(packed + j * 16);
                a[j] = vdotq_lane_s32(a[j], weights, pair, 0);
                b[j] = vdotq_lane_s32(b[j], weights, pair, 1);
            }
        }
        for (size_t j = 0; j < vectors; ++j) {
            const size_t offset = column + j * 4;
            const auto add = vld1q_f32(bias + offset);
            vst1q_f32(output + offset, vfmaq_n_f32(add, vcvtq_f32_s32(a[j]), factor));
            vst1q_f32(output + n_ + offset, vfmaq_n_f32(add, vcvtq_f32_s32(b[j]), factor));
            if (exact) {
                vst1q_s32(exact + offset, a[j]);
                vst1q_s32(exact + n_ + offset, b[j]);
            }
        }
#else
        for (size_t row = 0; row < 2; ++row) {
            for (size_t j = 0; j < channels; ++j) {
                int32_t value = sums_[column + j] * correction;
                for (size_t i = 0; i < k_; ++i) {
                    value += int32_t(rows[packed_activation_index(row, i)]) *
                             packed[(i / 4) * channels * 4 + j * 4 + i % 4];
                }
                const size_t offset = row * n_ + column + j;
                output[offset] = float(value) * factor + bias[column + j];
                if (exact)
                    exact[offset] = value;
            }
        }
#endif
    }
}

} // namespace b10c
