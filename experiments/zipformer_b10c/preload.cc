// Opt-in registration in the pinned research Encoder's ORT session.
#include "onnxruntime_c_api.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>

extern "C" OrtStatus *ORT_API_CALL RegisterCustomOps(OrtSessionOptions *,
                                                     const OrtApiBase *) noexcept;

namespace {
const OrtApiBase *original = nullptr;
const OrtApi *api = nullptr;
OrtApi wrapped;
OrtApiBase entry;
std::once_flag init;

OrtStatus *ORT_API_CALL create(const OrtEnv *env, const char *path,
                               const OrtSessionOptions *options, OrtSession **result) noexcept {
    const char *name = std::strrchr(path, '/');
    name = name ? name + 1 : path;
    if (std::strcmp(name, "encoder-b10c.int8.onnx") != 0)
        return api->CreateSession(env, path, options, result);
    OrtSessionOptions *copy = nullptr;
    auto *status = api->CloneSessionOptions(options, &copy);
    if (!status)
        status = RegisterCustomOps(copy, original);
    if (!status)
        status = api->CreateSession(env, path, copy, result);
    if (copy)
        api->ReleaseSessionOptions(copy);
    if (!status)
        std::fputs("B10-C Q2 Encoder session registered\n", stderr);
    return status;
}
} // namespace

extern "C" ORT_EXPORT const OrtApiBase *ORT_API_CALL OrtGetApiBase() noexcept {
    std::call_once(init, [] {
        const auto *path = std::getenv("EDGE_ASR_ORT_LIBRARY");
        const auto library = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : nullptr;
        using Get = const OrtApiBase *(*)();
        const auto get = library ? reinterpret_cast<Get>(dlsym(library, "OrtGetApiBase")) : nullptr;
        if (!get || std::strcmp(get()->GetVersionString(), "1.28.2") != 0) {
            std::fputs("B10-C requires EDGE_ASR_ORT_LIBRARY with ORT 1.28.2\n", stderr);
            std::abort();
        }
        original = get();
        api = original->GetApi(ORT_API_VERSION);
        if (!api)
            std::abort();
        wrapped = *api;
        wrapped.CreateSession = create;
        entry.GetApi = [](uint32_t version) noexcept -> const OrtApi * {
            return original->GetApi(version) ? &wrapped : nullptr;
        };
        entry.GetVersionString = original->GetVersionString;
    });
    return &entry;
}
