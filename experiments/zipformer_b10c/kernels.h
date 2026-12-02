// Zipformer research kernels. Operator eligibility is checked by the graph generator.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace b10c {

constexpr size_t channels = 32;
constexpr size_t maximum_k = 4096;

struct QuantizedRows {
    float scale;
    int32_t zero;
    bool finite;
};

// The quantizer covers both rows together, as ONNX DynamicQuantizeLinear does.
// Four bytes from each row are stored together as signed UINT8 minus 128.
constexpr size_t packed_activation_index(size_t row, size_t column) {
    return (column / 4) * 8 + row * 4 + column % 4;
}

QuantizedRows quantize(const float *input, size_t k, int8_t *rows);

class PackedWeights {
  public:
    PackedWeights(const int8_t *matrix, size_t k, size_t n);
    size_t k() const { return k_; }
    size_t n() const { return n_; }

    // The caller supplies disjoint output-channel tiles when using multiple workers.
    void multiply(const int8_t *rows, int32_t zero, float factor, const float *bias, size_t first,
                  size_t last, float *output, int32_t *exact = nullptr) const;

  private:
    size_t k_, n_;
    std::vector<int8_t> weights_;
    std::vector<int32_t> sums_;
};

void swoosh(const float *input, size_t count, float shift, float offset, float *output);

} // namespace b10c
