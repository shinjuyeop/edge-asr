#include "onnxruntime_c_api.h"
#include <dlfcn.h>
#include <time.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
const OrtApi *api;
void check(OrtStatus *error) {
  if (!error) return;
  std::fprintf(stderr, "%s\n", api->GetErrorMessage(error));
  api->ReleaseStatus(error);
  std::exit(1);
}
double us(clockid_t clock) {
  timespec t{};
  clock_gettime(clock, &t);
  return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
void report(const char *name, std::vector<double> values) {
  std::sort(values.begin(), values.end());
  std::printf("\"%s\":{\"p50\":%.4f,\"p95\":%.4f,\"p99\":%.4f}",
              name, values[values.size() * 50 / 100],
              values[values.size() * 95 / 100], values[values.size() * 99 / 100]);
}
}  // namespace

int main(int argc, char **argv) {
  if (argc != 5) {
    std::fputs("matmul-bench ORT MODEL THREADS PREPACK(0|1)\n", stderr);
    return 2;
  }
  void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!library) return 1;
  auto entry = reinterpret_cast<const OrtApiBase *(*)()>(dlsym(library, "OrtGetApiBase"));
  if (!entry || std::strcmp(entry()->GetVersionString(), "1.28.2") != 0) return 1;
  api = entry()->GetApi(ORT_API_VERSION);
  OrtSessionOptions *options = nullptr;
  OrtEnv *env = nullptr;
  OrtSession *session = nullptr;
  OrtAllocator *allocator = nullptr;
  int threads = std::atoi(argv[3]);
  check(api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "zipformer-matmul", &env));
  check(api->CreateSessionOptions(&options));
  check(api->SetIntraOpNumThreads(options, threads));
  check(api->AddSessionConfigEntry(options, "session.intra_op.allow_spinning", "0"));
  if (std::strcmp(argv[4], "0") == 0) {
    check(api->AddSessionConfigEntry(options, "session.disable_prepacking", "1"));
  }
  check(api->CreateSession(env, argv[2], options, &session));
  check(api->GetAllocatorWithDefaultOptions(&allocator));
  OrtTypeInfo *type = nullptr;
  const OrtTensorTypeAndShapeInfo *shape = nullptr;
  check(api->SessionGetInputTypeInfo(session, 0, &type));
  check(api->CastTypeInfoToTensorInfo(type, &shape));
  size_t rank = 0, count = 0;
  check(api->GetDimensionsCount(shape, &rank));
  check(api->GetTensorShapeElementCount(shape, &count));
  std::vector<int64_t> dims(rank);
  check(api->GetDimensions(shape, dims.data(), rank));
  OrtValue *x = nullptr;
  check(api->CreateTensorAsOrtValue(allocator, dims.data(), rank,
                                   ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &x));
  void *features = nullptr;
  check(api->GetTensorMutableData(x, &features));
  std::mt19937 random(932);
  std::uniform_real_distribution<float> data(-2.0, 2.0);
  std::generate_n(static_cast<float *>(features), count, [&] { return data(random); });
  const char *in = "x", *out = "out";
  std::vector<double> wall, cpu;
  double signature = 0;
  for (int i = 0; i < 300; ++i) {
    OrtValue *result = nullptr;
    const double cpu_start = us(CLOCK_PROCESS_CPUTIME_ID);
    const double begin = us(CLOCK_MONOTONIC);
    check(api->Run(session, nullptr, &in, &x, 1, &out, 1, &result));
    const double late = us(CLOCK_MONOTONIC);
    const double cpu_end = us(CLOCK_PROCESS_CPUTIME_ID);
    if (i >= 40) {
      wall.push_back(late - begin);
      cpu.push_back(cpu_end - cpu_start);
    }
    if (i == 299) {
      void *output = nullptr;
      check(api->GetTensorMutableData(result, &output));
      signature = static_cast<float *>(output)[0];
    }
    api->ReleaseValue(result);
  }
  std::printf("{\"threads\":%d,\"prepack\":%s,\"samples\":260,\"first_output\":%.9g,",
              threads, argv[4], signature);
  report("wall_us", wall);
  std::fputc(',', stdout);
  report("cpu_us", cpu);
  std::puts("}");
  api->ReleaseValue(x);
  api->ReleaseTypeInfo(type);
  api->ReleaseSession(session);
  api->ReleaseSessionOptions(options);
  api->ReleaseEnv(env);
}
