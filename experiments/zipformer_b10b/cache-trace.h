#ifndef EDGE_ASR_ZIPFORMER_CACHE_TRACE_H_
#define EDGE_ASR_ZIPFORMER_CACHE_TRACE_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <time.h>

namespace edge_asr_cache {

inline uint64_t clock_ns(clockid_t clock = CLOCK_MONOTONIC) {
  timespec t{};
  clock_gettime(clock, &t);
  return static_cast<uint64_t>(t.tv_sec) * 1000000000ULL + t.tv_nsec;
}

struct Phase {
  uint64_t wall = 0;
  uint64_t cpu = 0;
  uint64_t allocations = 0;
  uint64_t allocation_ns = 0;
  uint64_t bytes = 0;
  uint64_t copies = 0;
  uint64_t copy_ns = 0;
};

struct Trace {
  // The same thread calls stack, ORT, and unstack for a single stream.
  Phase stack, unstack;
  uint64_t ort = 0;
  uint64_t encoder = 0;
  uint64_t input_release = 0;
  uint64_t tail_release = 0;
};

inline thread_local Trace *active = nullptr;
inline thread_local Phase *cloning = nullptr;

struct Decode {
  Trace data;
  const char *path = std::getenv("EDGE_ASR_ZIPFORMER_CACHE_TRACE");
  const uint64_t start = path ? clock_ns() : 0;

  explicit Decode(bool single) {
    if (single && path) active = &data;
  }
  ~Decode() {
    if (active != &data) return;
    active = nullptr;
    const uint64_t total = clock_ns() - start;
    FILE *out = std::fopen(path, "a");
    if (!out) return;
    const auto emit = [out](const Phase &p) {
      for (auto number : {p.wall, p.cpu, p.allocations, p.allocation_ns,
                          p.bytes, p.copies, p.copy_ns}) {
        std::fprintf(out, ",%llu", static_cast<unsigned long long>(number));
      }
    };
    std::fprintf(out, "%llu,%llu", static_cast<unsigned long long>(start),
                 static_cast<unsigned long long>(total));
    emit(data.stack);
    emit(data.unstack);
    for (auto value : {data.encoder, data.ort, data.input_release,
                       data.tail_release}) {
      std::fprintf(out, ",%llu", static_cast<unsigned long long>(value));
    }
    std::fputc('\n', out);
    std::fclose(out);
  }
};

struct ClonePhase {
  Phase *phase;
  uint64_t wall = 0, cpu = 0;
  explicit ClonePhase(Phase *p) : phase(p) {
    if (phase) {
      cloning = phase;
      wall = clock_ns();
      cpu = clock_ns(CLOCK_THREAD_CPUTIME_ID);
    }
  }
  ~ClonePhase() {
    if (phase) {
      phase->cpu = clock_ns(CLOCK_THREAD_CPUTIME_ID) - cpu;
      phase->wall = clock_ns() - wall;
      cloning = nullptr;
    }
  }
};

inline uint64_t allocation_start() { return cloning ? clock_ns() : 0; }
inline void allocated(uint64_t start) {
  if (start) {
    ++cloning->allocations;
    cloning->allocation_ns += clock_ns() - start;
  }
}

template <typename T> void copy(const T *start, const T *end, T *dest) {
  const uint64_t before = cloning ? clock_ns() : 0;
  std::copy(start, end, dest);
  if (before) {
    cloning->copy_ns += clock_ns() - before;
    ++cloning->copies;
    cloning->bytes += (end - start) * sizeof(T);
  }
}

}  // namespace edge_asr_cache
#endif  // EDGE_ASR_ZIPFORMER_CACHE_TRACE_H_
