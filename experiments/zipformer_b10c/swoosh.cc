#include "kernels.h"

#include <Eigen/Core>
#include <limits>

namespace b10c {

void swoosh(const float *input, size_t count, float shift, float offset, float *output) {
    // Materialize only the destination. Eigen supplies vector exp and log.
    const Eigen::Map<const Eigen::ArrayXf> x(input, count);
    Eigen::Map<Eigen::ArrayXf> y(output, count);
    const auto shifted = x - shift;
    const auto logged = (shifted.exp() + 1.0f).log();
    y = (logged == std::numeric_limits<float>::infinity()).select(shifted, logged) - x * 0.08f -
        offset;
}

} // namespace b10c
