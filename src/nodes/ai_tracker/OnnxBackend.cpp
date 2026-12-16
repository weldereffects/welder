// ONNX Runtime, loaded at run time (see OnnxBackend.h).
#include <atomic>
#include "OnnxBackend.h"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <cstdlib>
#include <filesystem>
#include <system_error>

#include "../../ml/ML.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace strata::onnx {

namespace fs = std::filesystem;

namespace {

constexpr int kMinApi = 17;  // ONNX Runtime 1.17: everything used here

#ifdef _WIN32
const char* const kLibNames[] = {"onnxruntime.dll"};
void* openLib(const fs::path& p, bool global) {
    (void)global;
    return (void*)LoadLibraryExW(p.wstring().c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
}
void* symbol(void* lib, const char* name) { return (void*)GetProcAddress((HMODULE)lib, name); }
std::string lastError() {
    char b[256] = {0};
    FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, GetLastError(), 0, b, sizeof(b), nullptr);
    std::string s = b;
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}
#else
const char* const kLibNames[] = {"libonnxruntime.so", "libonnxruntime.so.1", "libonnxruntime.dylib"};
void* openLib(const fs::path& p, bool global) { return dlopen(p.string().c_str(), RTLD_NOW | (global ? RTLD_GLOBAL : RTLD_LOCAL)); }
void* symbol(void* lib, const char* name) { return dlsym(lib, name); }
std::string lastError() {
    const char* e = dlerror();
    return e ? e : "";
}
#endif

bool isFile(const fs::path& p) {
    std::error_code ec;
    return fs::is_regular_file(p, ec);
}
bool isDir(const fs::path& p) {
    std::error_code ec;
    return fs::is_directory(p, ec);
}

// The library in a folder (or the folder's lib/ sub-folder, as Microsoft's packages have it).
std::vector<fs::path> libsIn(const fs::path& dir) {
    std::vector<fs::path> v;
    for (const fs::path& d : {dir, dir / "lib", dir / "capi"})
        for (const char* n : kLibNames)
            if (isFile(d / n)) v.push_back(d / n);
    return v;
}

// The ML worker's venv (from its python) and its site-packages folders.
fs::path venvRoot() {
    const std::string py = ml::pythonPath();
    if (py.empty()) return {};
    return ml::fsPath(py).parent_path().parent_path();
}
std::vector<fs::path> sitePackages() {
    std::vector<fs::path> v;
    const fs::path root = venvRoot();
    if (root.empty()) return v;
    if (isDir(root / "Lib" / "site-packages")) v.push_back(root / "Lib" / "site-packages");
    std::error_code ec;
    if (isDir(root / "lib"))
        for (auto& e : fs::directory_iterator(root / "lib", ec))
            if (e.path().filename().string().rfind("python", 0) == 0 && isDir(e.path() / "site-packages")) v.push_back(e.path() / "site-packages");
    return v;
}

// The CUDA libraries the CUDA provider needs, from the ML worker's PyTorch, loaded ahead of it so the
// provider finds them already in the process (as the onnxruntime-gpu Python package does).
void preloadCudaLibraries() {
    static std::once_flag once;
    std::call_once(once, [] {
        std::vector<fs::path> libs;
        auto take = [&](const fs::path& dir, const std::vector<std::string>& prefixes) {
            std::error_code ec;
            if (!isDir(dir)) return;
            std::vector<fs::path> found;
            for (auto& e : fs::directory_iterator(dir, ec)) {
                const std::string n = e.path().filename().string();
                for (auto& pre : prefixes)
                    if (n.rfind(pre, 0) == 0 && (n.find(".dll") != std::string::npos || n.find(".so") != std::string::npos)) found.push_back(e.path());
            }
            std::sort(found.begin(), found.end());
            libs.insert(libs.end(), found.begin(), found.end());
        };
        const std::vector<std::string> names = {"cudart", "libcudart", "nvJitLink", "libnvJitLink", "cublasLt", "libcublasLt", "cublas64", "libcublas.",
                                                "cufft", "libcufft", "curand", "libcurand", "cudnn", "libcudnn", "nvrtc", "libnvrtc"};
        for (auto& sp : sitePackages()) {
            take(sp / "torch" / "lib", names);  // Windows: PyTorch's own copies
            std::error_code ec;
            if (isDir(sp / "nvidia"))  // Linux: the nvidia-* wheels
                for (auto& e : fs::directory_iterator(sp / "nvidia", ec)) take(e.path() / "lib", names);
        }
        // a few passes: a library whose dependency comes later in the list loads on the next pass
        std::vector<bool> done(libs.size(), false);
        for (int pass = 0; pass < 4; ++pass) {
            bool any = false;
            for (size_t i = 0; i < libs.size(); ++i)
                if (!done[i] && openLib(libs[i], true)) done[i] = any = true;
            if (!any) break;
        }
    });
}

// Every place the library may be, in the order they're tried (r.searched lists the folders looked in).
std::vector<fs::path> runtimeCandidates(RuntimeInfo& r) {
    std::vector<fs::path> cands;
    if (const char* e = std::getenv("WELDER_ONNXRUNTIME"); e && *e) {
        const fs::path p = ml::fsPath(e);
        if (isFile(p)) cands.push_back(p);
        else for (auto& l : libsIn(p)) cands.push_back(l);
        r.searched.push_back(ml::pathString(p));
    }
#ifdef _WIN32
    {
        wchar_t exe[MAX_PATH] = {0};
        GetModuleFileNameW(nullptr, exe, MAX_PATH);
        const fs::path dir = fs::path(exe).parent_path();
        for (auto& l : libsIn(dir)) cands.push_back(l);
        r.searched.push_back(ml::pathString(dir));
    }
#else
    {
        std::error_code ec;
        const fs::path dir = fs::read_symlink("/proc/self/exe", ec).parent_path();
        if (!ec) {
            for (auto& l : libsIn(dir)) cands.push_back(l);
            r.searched.push_back(ml::pathString(dir));
        }
    }
#endif
    const std::string home = ml::home();
    if (!home.empty()) {
        const fs::path d = ml::fsPath(home) / "onnxruntime";
        for (auto& l : libsIn(d)) cands.push_back(l);
        r.searched.push_back(ml::pathString(d));
    }
    for (auto& sp : sitePackages()) {
        for (auto& l : libsIn(sp / "onnxruntime" / "capi")) cands.push_back(l);
        r.searched.push_back(ml::pathString(sp / "onnxruntime" / "capi"));
    }
    return cands;
}

RuntimeInfo loadRuntime() {
    RuntimeInfo r;
    const std::vector<fs::path> cands = runtimeCandidates(r);
    if (cands.empty()) {
        r.error = "ONNX Runtime isn't installed (download it in the AITracker's ML section)";
        return r;
    }
    preloadCudaLibraries();
    std::string errs;
    for (auto& c : cands) {
        void* lib = openLib(c, false);
        if (!lib) {
            errs += ml::pathString(c) + ": " + lastError() + "\n";
            continue;
        }
        using GetBase = const OrtApiBase*(ORT_API_CALL*)();
        auto getBase = (GetBase)symbol(lib, "OrtGetApiBase");
        const OrtApiBase* base = getBase ? getBase() : nullptr;
        if (!base) {
            errs += ml::pathString(c) + ": not an ONNX Runtime library\n";
            continue;
        }
        const OrtApi* api = nullptr;
        int v = ORT_API_VERSION;
        for (; v >= kMinApi && !api; --v) api = base->GetApi((uint32_t)v);
        if (!api) {
            errs += ml::pathString(c) + ": ONNX Runtime " + base->GetVersionString() + " is too old (1.17 or newer is needed)\n";
            continue;
        }
        Ort::InitApi(api);
        r.ok = true;
        r.library = ml::pathString(c);
        r.version = base->GetVersionString();
        r.apiVersion = v + 1;
        return r;
    }
    r.error = "ONNX Runtime didn't load:\n" + errs;
    return r;
}

#ifdef _WIN32
std::wstring ortPath(const std::string& p) { return ml::fsPath(p).wstring(); }
#else
std::string ortPath(const std::string& p) { return p; }
#endif

std::string what(const std::exception& e) {
    std::string s = e.what();
    if (s.size() > 600) s = s.substr(0, 600) + "...";
    return s;
}

}  // namespace

Device deviceFromString(const std::string& s) {
    if (s == "cuda" || s == "gpu") return Device::Cuda;
    if (s == "cpu") return Device::Cpu;
    return Device::Auto;
}

const RuntimeInfo& runtime() {
    // Loaded once it loads. Until then it's tried again (at most every 2 s), so ONNX Runtime downloaded
    // from the ML section works without restarting Welder. Each try is a new object that is never
    // changed or freed, so a reference handed out earlier stays valid on any thread.
    static std::mutex m;
    static std::atomic<const RuntimeInfo*> cur{nullptr};
    static double last = 0;
    const RuntimeInfo* r = cur.load();
    if (r && r->ok) return *r;
    std::lock_guard<std::mutex> l(m);
    r = cur.load();
    const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (!r || (!r->ok && now - last > 2.0)) {
        last = now;
        r = new RuntimeInfo(loadRuntime());
        cur.store(r);
    }
    return *r;
}

std::string findRuntimeLibrary() {
    RuntimeInfo scratch;
    const std::vector<fs::path> c = runtimeCandidates(scratch);
    return c.empty() ? std::string() : ml::pathString(c.front());
}

std::string Session::metadata(const std::string& key) const {
    for (auto& [k, v] : meta)
        if (k == key) return v;
    return "";
}

namespace {
std::atomic<int> gLiveSessions{0};
}

Session::Session() { ++gLiveSessions; }
Session::~Session() {
    session.reset();
    --gLiveSessions;
}
int Session::liveCount() { return gLiveSessions.load(); }

std::vector<std::string> Backend::openPaths() {
    std::lock_guard<std::mutex> l(m_);
    std::vector<std::string> r;
    for (auto& s : open_) r.push_back(s->path);
    return r;
}

Backend& Backend::instance() {
    static Backend b;
    return b;
}

Ort::Env& Backend::env() {
    std::lock_guard<std::mutex> l(m_);
    if (!env_) env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "welder");
    return *env_;
}

bool Backend::isOpen(const std::string& path) {
    std::lock_guard<std::mutex> l(m_);
    for (auto& s : open_)
        if (s->path == path) return true;
    return false;
}

std::shared_ptr<Session> Backend::acquire(const std::string& path, Device device, std::string* err) {
    const RuntimeInfo& rt = runtime();
    if (!rt.ok) {
        if (err) *err = rt.error;
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> l(m_);
        for (auto& s : open_)
            if (s->path == path && (device == Device::Auto || (device == Device::Cuda) == (s->provider == "CUDA"))) return s;
    }
    if (!isFile(ml::fsPath(path))) {
        if (err) *err = "the model file is missing: " + path;
        return nullptr;
    }
    Ort::Env& e = env();
    auto s = std::make_shared<Session>();
    s->path = path;
    if (const char* d = std::getenv("WELDER_ONNX_DEVICE"); d && *d && device == Device::Auto) device = deviceFromString(d);
    auto open = [&](bool cuda) {
        Ort::SessionOptions so;
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (cuda) {
            OrtCUDAProviderOptionsV2* opts = nullptr;
            Ort::ThrowOnError(Ort::GetApi().CreateCUDAProviderOptions(&opts));
            std::unique_ptr<OrtCUDAProviderOptionsV2, void (*)(OrtCUDAProviderOptionsV2*)> hold(opts, [](OrtCUDAProviderOptionsV2* o) {
                Ort::GetApi().ReleaseCUDAProviderOptions(o);
            });
            const char* keys[] = {"device_id", "arena_extend_strategy", "cudnn_conv_algo_search"};
            const std::string devId = std::getenv("WELDER_ML_DEVICE_INDEX") ? std::getenv("WELDER_ML_DEVICE_INDEX") : "0";
            const char* vals[] = {devId.c_str(), "kSameAsRequested", "HEURISTIC"};
            Ort::ThrowOnError(Ort::GetApi().UpdateCUDAProviderOptions(opts, keys, vals, 3));
            so.AppendExecutionProvider_CUDA_V2(*opts);
        }
        s->session = std::make_unique<Ort::Session>(e, ortPath(path).c_str(), so);
        s->provider = cuda ? "CUDA" : "CPU";
    };
    std::string cudaWhy;
    if (device != Device::Cpu) {
        try {
            open(true);
        } catch (const std::exception& ex) {
            cudaWhy = what(ex);
            s->session.reset();
        }
    }
    if (!s->session) {
        if (device == Device::Cuda) {
            if (err) *err = "couldn't start the model on the GPU (CUDA): " + cudaWhy;
            return nullptr;
        }
        try {
            open(false);
        } catch (const std::exception& ex) {
            if (err) *err = "couldn't open the model: " + what(ex);
            return nullptr;
        }
        if (cudaWhy.find("not enabled in this build") != std::string::npos)  // the CPU package of ONNX Runtime
            s->note = "running on the CPU (this ONNX Runtime has no CUDA: an NVIDIA card needs its CUDA build)";
        else if (!cudaWhy.empty()) s->note = "running on the CPU: CUDA didn't start (" + cudaWhy + ")";
    }
    Ort::AllocatorWithDefaultOptions alloc;
    for (size_t i = 0; i < s->session->GetInputCount(); ++i) s->inputs.push_back(s->session->GetInputNameAllocated(i, alloc).get());
    for (size_t i = 0; i < s->session->GetOutputCount(); ++i) s->outputs.push_back(s->session->GetOutputNameAllocated(i, alloc).get());
    try {
        Ort::ModelMetadata md = s->session->GetModelMetadata();
        for (auto& k : md.GetCustomMetadataMapKeysAllocated(alloc)) {
            auto v = md.LookupCustomMetadataMapAllocated(k.get(), alloc);
            s->meta.push_back({k.get(), v ? v.get() : ""});
        }
    } catch (const std::exception&) {
    }
    std::lock_guard<std::mutex> l(m_);
    open_.push_back(s);
    return s;
}

void Backend::release(const std::string& path) {
    std::lock_guard<std::mutex> l(m_);
    open_.erase(std::remove_if(open_.begin(), open_.end(), [&](const std::shared_ptr<Session>& s) { return s->path == path; }), open_.end());
}

void Backend::releaseAll() {
    std::lock_guard<std::mutex> l(m_);
    open_.clear();
}

}  // namespace strata::onnx
