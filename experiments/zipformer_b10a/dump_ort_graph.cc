// Dump the optimized ORT graph using the same shared library as sherpa-onnx.
#include "onnxruntime_c_api.h"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

const OrtApi* api;

void check(OrtStatus* status) {
    if (status == nullptr) return;
    std::fprintf(stderr, "%s\n", api->GetErrorMessage(status));
    api->ReleaseStatus(status);
    std::exit(1);
}

int main(int argc, char** argv) {
    if (argc != 4 || access(argv[3], F_OK) == 0) {
        std::fputs("usage: dump_ort_graph libonnxruntime.so encoder.onnx new-output.onnx\n", stderr);
        return 2;
    }
    void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        std::fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    auto entry = reinterpret_cast<const OrtApiBase* (*)()>(dlsym(library, "OrtGetApiBase"));
    if (!entry || std::strcmp(entry()->GetVersionString(), "1.28.2") != 0) {
        std::fputs("ORT 1.28.2 is required\n", stderr);
        return 1;
    }
    api = entry()->GetApi(ORT_API_VERSION);
    if (!api) return 1;
    OrtEnv* env = nullptr;
    OrtSessionOptions* options = nullptr;
    OrtSession* session = nullptr;
    check(api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "b10a", &env));
    check(api->CreateSessionOptions(&options));
    check(api->SetIntraOpNumThreads(options, 2));
    check(api->AddSessionConfigEntry(options, "session.intra_op.allow_spinning", "0"));
    check(api->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL));
    check(api->SetOptimizedModelFilePath(options, argv[3]));
    check(api->CreateSession(env, argv[2], options, &session));
    api->ReleaseSession(session);
    api->ReleaseSessionOptions(options);
    api->ReleaseEnv(env);
    return 0;
}
