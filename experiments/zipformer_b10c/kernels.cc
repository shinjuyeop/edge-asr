#include "kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace b10c {

QuantizedRows quantize(const float *input, size_t count, int8_t *rows) {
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
    for (; at + 16 <= count; at += 16) {
        const auto convert = [divisor, center](const float *values) {
            return vqmovn_s32(
                vaddq_s32(vcvtnq_s32_f32(vdivq_f32(vld1q_f32(values), divisor)), center));
        };
        const auto lower = vcombine_s16(convert(input + at), convert(input + at + 4));
        const auto upper = vcombine_s16(convert(input + at + 8), convert(input + at + 12));
        vst1q_s8(rows + at, vcombine_s8(vqmovn_s16(lower), vqmovn_s16(upper)));
    }
#endif
    for (; at < count; ++at) {
        const int32_t q = static_cast<int32_t>(std::nearbyint(input[at] / scale)) + zero - 128;
        rows[at] = static_cast<int8_t>(std::clamp(q, -128, 127));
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
        int32x4_t a[4], b[4];
        for (size_t j = 0; j < 4; ++j) {
            a[j] = vmulq_n_s32(vld1q_s32(sums_.data() + column + j * 4), correction);
            b[j] = a[j];
        }
        for (size_t depth = 0; depth < k_; depth += 4, packed += 64) {
            int32_t x, y;
            std::memcpy(&x, rows + depth, sizeof(x));
            std::memcpy(&y, rows + k_ + depth, sizeof(y));
            const auto pair = vreinterpret_s8_s32(vset_lane_s32(y, vdup_n_s32(x), 1));
            for (size_t j = 0; j < 4; ++j) {
                const auto weights = vld1q_s8(packed + j * 16);
                a[j] = vdotq_lane_s32(a[j], weights, pair, 0);
                b[j] = vdotq_lane_s32(b[j], weights, pair, 1);
            }
        }
        for (size_t j = 0; j < 4; ++j) {
            const size_t offset = column + j * 4;
            const auto add = vld1q_f32(bias + offset);
            vst1q_f32(output + offset, vaddq_f32(vmulq_n_f32(vcvtq_f32_s32(a[j]), factor), add));
            vst1q_f32(output + n_ + offset,
                      vaddq_f32(vmulq_n_f32(vcvtq_f32_s32(b[j]), factor), add));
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
                    value += int32_t(rows[row * k_ + i]) *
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
