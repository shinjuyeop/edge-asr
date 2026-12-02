#include "kernels.h"

#include <Eigen/Core>

#include <cmath>
#include <limits>

namespace b10c {

void swoosh(const float *input, size_t count, float shift, float offset, float *output) {
    namespace e = Eigen::internal;
    using Packet = e::packet_traits<float>::type;
    constexpr size_t lanes = e::packet_traits<float>::size;
    const float infinity = std::numeric_limits<float>::infinity();
    const auto s = e::pset1<Packet>(shift), o = e::pset1<Packet>(offset);
    const auto one = e::pset1<Packet>(1.0f), scale = e::pset1<Packet>(0.08f);
    const auto inf = e::pset1<Packet>(infinity);
    size_t i = 0;
    for (; i + lanes <= count; i += lanes) {
        const auto x = e::ploadu<Packet>(input + i);
        const auto shifted = e::psub(x, s);
        const auto logged = e::plog(e::padd(e::pexp(shifted), one));
        const auto softplus = e::pselect(e::pcmp_eq(logged, inf), shifted, logged);
        e::pstoreu(output + i, e::psub(e::psub(softplus, e::pmul(x, scale)), o));
    }
    for (; i < count; ++i) {
        const float x = input[i], shifted = x - shift;
        const float logged = std::log(std::exp(shifted) + 1.0f);
        output[i] = (logged == infinity ? shifted : logged) - 0.08f * x - offset;
    }
}

} // namespace b10c
