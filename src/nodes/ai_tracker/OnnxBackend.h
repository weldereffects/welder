// ONNX Runtime for the AI tracker: the library found and loaded at run time, one Ort::Env, and
// inference sessions opened lazily (on the first job that needs a model) and closed on request, so
// a model only holds VRAM while it's tracking.
//
// The library isn't linked: Welder runs without it, and the AITracker says what's missing. It is
// looked for, in order, at
//   - WELDER_ONNXRUNTIME (the library file, or a folder holding it),
//   - next to the program (onnxruntime.dll / libonnxruntime.so*),
//   - <ML home>/onnxruntime (where the model download puts Microsoft's release package),
//   - the ML worker's Python onnxruntime package (CPU only, as a last resort).
// GPU: the CUDA provider needs the CUDA 12 runtime, cuBLAS and cuDNN 9. Those already sit in the
// ML worker's PyTorch (torch/lib on Windows, the nvidia/* wheels on Linux): they're loaded from
// there first, so nothing else needs installing. When CUDA can't start (no NVIDIA GPU, a library
// missing, out of memory) the session opens on the CPU instead and says why.
#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifndef ORT_API_MANUAL_INIT
#define ORT_API_MANUAL_INIT
#endif
#include "onnxruntime_cxx_api.h"

namespace strata::onnx {

enum class Device { Auto, Cuda, Cpu };
Device deviceFromString(const std::string& s);  // "auto" | "cuda" | "cpu" (WELDER_ONNX_DEVICE)

struct RuntimeInfo {
    bool ok = false;
    std::string library;  // the file loaded
    std::string version;  // ORT's version string
    int apiVersion = 0;   // the C API version in use
    std::string error;    // why not (ok = false)
    std::vector<std::string> searched;
};

// Loads the library (thread-safe) and initialises the C++ API. Once it has loaded, later calls return the
// same; until then each call (at most every 2 s) looks again, so a library installed meanwhile is found.
const RuntimeInfo& runtime();
// Where the library would be loaded from, without loading it ("" = none found): the ML section's check.
std::string findRuntimeLibrary();

// An open model.
struct Session {
    Session();
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    // Sessions alive anywhere (open in the backend or still held by a job). Their weights stay in
    // memory (VRAM on CUDA) until this drops; tests use it to check a model was really let go.
    static int liveCount();
    std::unique_ptr<Ort::Session> session;
    std::string path;
    std::string provider;  // "CUDA" or "CPU"
    std::string note;      // why it fell back to the CPU, when it did
    std::vector<std::string> inputs, outputs;
    std::string metadata(const std::string& key) const;
    std::vector<std::pair<std::string, std::string>> meta;
};

class Backend {
public:
    static Backend& instance();
    Ort::Env& env();
    // The session for `path` (opened now if it isn't open yet). Null with `err` when it can't open.
    std::shared_ptr<Session> acquire(const std::string& path, Device device, std::string* err);
    // Close the session for `path` (frees its memory once no job holds it); all of them.
    void release(const std::string& path);
    void releaseAll();
    bool isOpen(const std::string& path);
    std::vector<std::string> openPaths();

private:
    Backend() = default;
    std::mutex m_;
    std::unique_ptr<Ort::Env> env_;
    std::vector<std::shared_ptr<Session>> open_;
};

}  // namespace strata::onnx
