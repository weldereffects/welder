#include "ML.h"

#include "../core/CacheDir.h"
#include "../core/Process.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#include <tlhelp32.h>
#ifndef PROCESS_QUERY_LIMITED_INFORMATION
#define PROCESS_QUERY_LIMITED_INFORMATION 0x1000
#endif
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace strata::ml {

namespace {

std::mutex gM;
std::string gHome, gAppDir;
std::string gPreferredHome;  // Preferences > ML models

fs::path P(const std::string& s) { return fsPath(s); }
std::string S(const fs::path& p) { return pathString(p); }

bool exists(const std::string& p) {
    std::error_code ec;
    return fs::exists(P(p), ec);
}

bool readFile(const std::string& path, std::string& out) {
    std::ifstream f(P(path), std::ios::binary);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

json readJson(const std::string& path) {
    std::string s;
    if (!readFile(path, s)) return nullptr;
    try {
        return json::parse(s);
    } catch (...) {
        return nullptr;
    }
}

bool writeFileAtomic(const std::string& path, const std::string& data) {
    std::string tmp = path + ".tmp";
    {
        std::ofstream f(P(tmp), std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write(data.data(), (std::streamsize)data.size());
        if (!f) return false;
    }
    std::error_code ec;
    fs::rename(P(tmp), P(path), ec);
    if (ec) {  // Windows runtimes may refuse to rename over an existing file
        fs::remove(P(path), ec);
        ec.clear();
        fs::rename(P(tmp), P(path), ec);
    }
    return !ec;
}

double nowSeconds() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// IEEE half <-> float
uint16_t toHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffff;
    if (((x >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00 | (mant ? 0x200 : 0));  // inf / nan
    if (exp >= 31) return (uint16_t)(sign | 0x7c00);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t h = mant >> shift;
        if ((mant >> (shift - 1)) & 1) h += 1;  // round
        return (uint16_t)(sign | h);
    }
    uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);
    if (mant & 0x1000) h += 1;  // round to nearest (may carry into the exponent: fine)
    return (uint16_t)h;
}

float fromHalf(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) x = sign;
        else {
            exp = 1;
            while (!(mant & 0x400)) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3ff;
            x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) x = sign | 0x7f800000 | (mant << 13);
    else x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

#ifdef _WIN32
std::wstring W(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, 0);
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}
bool spawn(const std::wstring& cmd, DWORD flags, std::string* err) {
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::wstring c = cmd;
    if (!CreateProcessW(nullptr, c.data(), nullptr, nullptr, FALSE, flags, nullptr, nullptr, &si, &pi)) {
        if (err) *err = "could not start the process (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return true;
}
// Start the worker with its stdout/stderr going to logPath, so whatever Python prints before the worker
// opens its log (the venv launcher's "No Python at ...", a failed import) is kept (#81: it was lost, and
// nothing said why the worker didn't start). Only that one handle is inherited. *proc: the process.
bool spawnLogged(const std::wstring& cmd, const std::wstring& logPath, DWORD flags, std::string* err, HANDLE* proc) {
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE lf = CreateFileW(logPath.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, &sa,
                            OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (lf == INVALID_HANDLE_VALUE) return spawn(cmd, flags, err);
    SIZE_T attrSize = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attrSize);
    std::vector<char> attrBuf(attrSize);
    auto* attrs = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attrBuf.data());
    HANDLE inherit[1] = {lf};
    if (!InitializeProcThreadAttributeList(attrs, 1, 0, &attrSize) ||
        !UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit, sizeof(inherit), nullptr, nullptr)) {
        CloseHandle(lf);
        return spawn(cmd, flags, err);
    }
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = nullptr;
    si.StartupInfo.hStdOutput = lf;
    si.StartupInfo.hStdError = lf;
    si.lpAttributeList = attrs;
    PROCESS_INFORMATION pi{};
    std::wstring c = cmd;
    const BOOL ok = CreateProcessW(nullptr, c.data(), nullptr, nullptr, TRUE, flags | EXTENDED_STARTUPINFO_PRESENT, nullptr,
                                   nullptr, &si.StartupInfo, &pi);
    const DWORD e = GetLastError();
    DeleteProcThreadAttributeList(attrs);
    CloseHandle(lf);
    if (!ok) {
        if (err) *err = "could not start the process (error " + std::to_string(e) + ")";
        return false;
    }
    CloseHandle(pi.hThread);
    if (proc) *proc = pi.hProcess;
    else CloseHandle(pi.hProcess);
    return true;
}
#else
// Start a detached process (double fork so it never becomes a zombie of ours). *started: its process id.
bool spawn(const std::vector<std::string>& args, const std::string& logPath, std::string* err, long long* started = nullptr) {
    int fds[2] = {-1, -1};
    if (started && pipe(fds) != 0) fds[0] = fds[1] = -1;
    pid_t pid = fork();
    if (pid < 0) {
        if (err) *err = "fork failed";
        if (fds[0] >= 0) close(fds[0]), close(fds[1]);
        return false;
    }
    if (pid == 0) {
        setsid();
        pid_t p2 = fork();
        if (p2 != 0) {
            if (fds[1] >= 0) {
                long long v = p2 > 0 ? (long long)p2 : 0;
                ssize_t w = write(fds[1], &v, sizeof(v));
                (void)w;
            }
            _exit(0);
        }
        if (fds[0] >= 0) close(fds[0]), close(fds[1]);
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) dup2(devnull, 0);
        int lf = logPath.empty() ? -1 : open(logPath.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (lf >= 0) {
            dup2(lf, 1);
            dup2(lf, 2);
        }
        std::vector<char*> av;
        for (auto& a : args) av.push_back(const_cast<char*>(a.c_str()));
        av.push_back(nullptr);
        execvp(av[0], av.data());
        _exit(127);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    if (fds[0] >= 0) {
        close(fds[1]);
        long long v = 0;
        if (read(fds[0], &v, sizeof(v)) == (ssize_t)sizeof(v) && started) *started = v;
        close(fds[0]);
    }
    return true;
}
#endif

}  // namespace

// ------------------------------------------------------------ locations
std::string home() {
    std::lock_guard<std::mutex> l(gM);
    if (!gHome.empty()) return gHome;
    if (const char* e = std::getenv("STRATA_ML_HOME"); e && *e) return e;
    return gPreferredHome.empty() ? defaultHome() : gPreferredHome;
}

bool homeFromEnv() {
    const char* e = std::getenv("STRATA_ML_HOME");
    return e && *e;
}

void setPreferredHome(const std::string& dir) {
    std::lock_guard<std::mutex> l(gM);
    gPreferredHome = dir;
}

std::string defaultHome() {
#ifdef _WIN32
    const char* la = std::getenv("LOCALAPPDATA");
    std::string base = la && *la ? la : (std::string(std::getenv("USERPROFILE") ? std::getenv("USERPROFILE") : "C:") + "\\AppData\\Local");
    if (!fs::exists(base + "\\Welder\\ml") && fs::exists(base + "\\Strata\\ml")) return base + "\\Strata\\ml";  // models from before the rename
    return base + "\\Welder\\ml";
#else
    const char* x = std::getenv("XDG_DATA_HOME");
    std::string base = x && *x ? x : std::string(std::getenv("HOME") ? std::getenv("HOME") : "/tmp") + "/.local/share";
    if (!fs::exists(base + "/welder/ml") && fs::exists(base + "/strata/ml")) return base + "/strata/ml";  // models from before the rename
    return base + "/welder/ml";
#endif
}

void setHome(const std::string& dir) {
    std::lock_guard<std::mutex> l(gM);
    gHome = dir;
}

void setAppDir(const std::string& exeDir) {
    std::lock_guard<std::mutex> l(gM);
    gAppDir = exeDir;
}

std::string packageDir() {
    std::vector<std::string> c;
    if (const char* e = std::getenv("STRATA_ML_PACKAGE"); e && *e) c.push_back(e);
    {
        std::lock_guard<std::mutex> l(gM);
        if (!gAppDir.empty()) {
            c.push_back(S(P(gAppDir) / "ml"));
            c.push_back(S(P(gAppDir) / ".." / "ml"));
            c.push_back(S(P(gAppDir) / ".." / "Resources" / "ml"));  // macOS app
        }
    }
#ifdef STRATA_ML_SOURCE_DIR
    c.push_back(STRATA_ML_SOURCE_DIR);
#endif
    for (auto& d : c)
        if (exists(S(P(d) / "strata_ml_worker.py"))) return S(fs::weakly_canonical(P(d)));
    return "";
}

// ------------------------------------------------------------ copied ML homes
std::string uvLauncherTarget(const std::string& exe) {
    // the resource's name, as Windows stores it (UTF-16LE)
    static const std::string marker = [] {
        std::string m;
        for (char c : std::string("UV_PYTHON_PATH")) m += c, m += '\0';
        return m;
    }();
    if (exe.find(marker) == std::string::npos) return "";
    // the resource's data is the path's UTF-8 bytes: an absolute (or relative) path ending in python.exe
    auto lower = [](std::string t) {
        for (auto& c : t) c = (char)std::tolower((unsigned char)c);
        return t;
    };
    const size_t n = exe.size();
    for (size_t i = 0; i + 10 < n; ++i) {
        const unsigned char c = (unsigned char)exe[i];
        const bool drive = std::isalpha(c) && exe[i + 1] == ':' && (exe[i + 2] == '\\' || exe[i + 2] == '/');
        const bool unc = c == '\\' && exe[i + 1] == '\\';
        if (!drive && !unc) continue;
        if (i > 0 && (unsigned char)exe[i - 1] >= 0x20 && exe[i - 1] != '"') continue;  // inside other text
        size_t j = i;
        while (j < n && ((unsigned char)exe[j] >= 0x20 && exe[j] != 0x7f)) ++j;
        const std::string run = exe.substr(i, j - i), low = lower(run);
        for (const char* tail : {"\\python.exe", "/python.exe", "\\pythonw.exe", "/pythonw.exe"}) {
            auto at = low.find(tail);
            if (at != std::string::npos) return run.substr(0, at + std::strlen(tail));
        }
        i = j;
    }
    return "";
}

// Set up ML puts Python itself in <ml home>/python, so an ML home can be copied to another machine (an
// offline one, say) or another folder. The environments' pyvenv.cfg (and on Linux their bin/python link)
// still name where Python was on the first machine: point them at <ml home>/python's copy instead.
namespace {

// The Python install in <ml home>/python for version "3.12" (the real folder, not uv's minor-version link).
fs::path homePython(const fs::path& pyRoot, const std::string& mm) {
    std::error_code ec;
    std::vector<fs::path> c;
    for (auto& e : fs::directory_iterator(pyRoot, ec)) {
        const std::string n = S(e.path().filename());
        if (n.rfind("cpython-" + mm + ".", 0) != 0 || e.is_symlink(ec) || !e.is_directory(ec)) continue;
#ifdef _WIN32
        if (fs::exists(e.path() / "python.exe", ec)) c.push_back(e.path());
#else
        if (fs::exists(e.path() / "bin" / ("python" + mm), ec)) c.push_back(e.path());
#endif
    }
    if (c.empty()) return {};
    std::sort(c.begin(), c.end());
    return c.back();
}

// On Windows, uv makes a venv's Scripts\python.exe (and pythonw.exe) a small launcher with the Python it
// runs written into it, and that path goes through uv's minor-version link (python\cpython-3.12-...), a
// junction that copying an ML home loses. On the copy the launcher fails ("uv trampoline failed to spawn
// Python child process ... os error 2") even after pyvenv.cfg is fixed (#81). Swap a broken one for
// CPython's own venv launcher (<python>\Lib\venv\scripts\nt\python.exe), which reads pyvenv.cfg's home.
bool fixVenvLaunchers(const fs::path& venv, const fs::path& home) {
    std::error_code ec;
    bool changed = false;
    for (const char* name : {"python.exe", "pythonw.exe"}) {
        const fs::path exe = venv / "Scripts" / name;
        std::string bytes;
        if (!fs::is_regular_file(exe, ec) || !readFile(S(exe), bytes)) continue;
        std::string target = uvLauncherTarget(bytes);
        if (target.empty()) continue;
        fs::path t = P(target);
        if (t.is_relative()) t = exe.parent_path() / t;
        if (fs::exists(t, ec)) continue;
        const fs::path stock = home / "Lib" / "venv" / "scripts" / "nt" / name;
        if (!fs::is_regular_file(stock, ec)) {
            std::fprintf(stderr, "[ml] %s points at %s, which isn't here, and %s has no venv launcher to use instead\n",
                         S(exe).c_str(), target.c_str(), S(home).c_str());
            continue;
        }
        const fs::path tmp = exe.parent_path() / (std::string(name) + ".new");
        fs::copy_file(stock, tmp, fs::copy_options::overwrite_existing, ec);
        if (ec) continue;
        fs::rename(tmp, exe, ec);
        if (ec) {
            fs::remove(tmp, ec);
            continue;
        }
        std::fprintf(stderr, "[ml] %s pointed at %s, which isn't here; it's now Python's own venv launcher\n", S(exe).c_str(),
                     target.c_str());
        changed = true;
    }
    return changed;
}

bool repairVenv(const fs::path& venv, const fs::path& pyRoot) {
    std::error_code ec;
    const fs::path cfgPath = venv / "pyvenv.cfg";
    std::string cfg;
    if (!readFile(S(cfgPath), cfg)) return false;
    std::string oldHome, mm;
    std::stringstream in(cfg);
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq), v = line.substr(eq + 1);
        auto trim = [](std::string& t) {
            while (!t.empty() && (t.back() == ' ' || t.back() == '\t')) t.pop_back();
            while (!t.empty() && (t.front() == ' ' || t.front() == '\t')) t.erase(t.begin());
        };
        trim(k);
        trim(v);
        if (k == "home") oldHome = v;
        if (k == "version_info" || (k == "version" && mm.empty())) {
            auto d1 = v.find('.');
            auto d2 = d1 == std::string::npos ? d1 : v.find('.', d1 + 1);
            mm = v.substr(0, d2);
        }
    }
    if (oldHome.empty() || mm.empty()) return false;
#ifdef _WIN32
    const bool ok = fs::exists(P(oldHome) / "python.exe", ec);
#else
    const bool ok = fs::exists(P(oldHome) / ("python" + mm), ec) && fs::exists(venv / "bin" / "python", ec);
#endif
    if (ok) return fixVenvLaunchers(venv, P(oldHome));
    const fs::path inst = homePython(pyRoot, mm);
    if (inst.empty()) return false;
#ifdef _WIN32
    const std::string newHome = S(inst);
#else
    const std::string newHome = S(inst / "bin");
#endif
    // every line naming the old Python (home, and executable / command when a tool wrote them)
    std::string out;
    std::stringstream in2(cfg);
    for (std::string line; std::getline(in2, line);) {
        std::string::size_type at;
        while (!oldHome.empty() && (at = line.find(oldHome)) != std::string::npos) line.replace(at, oldHome.size(), newHome);
        out += line + "\n";
    }
    if (!writeFileAtomic(S(cfgPath), out)) return false;
#ifndef _WIN32
    // bin/python is a link to the old Python (python3, python3.12 link to it)
    const fs::path link = venv / "bin" / "python";
    fs::remove(link, ec);
    fs::create_symlink(inst / "bin" / ("python" + mm), link, ec);
#endif
    std::fprintf(stderr, "[ml] %s now uses %s (the ML home was copied)\n", S(venv).c_str(), newHome.c_str());
    fixVenvLaunchers(venv, inst);
    return true;
}

}  // namespace

// Why an environment can't start: its pyvenv.cfg names a Python that isn't on this machine (and
// <ml home>/python has none to point it at). "" when it looks fine. An ML home set up by an older
// Welder keeps Python in the user profile, so a copy of it on an offline machine has none (#81).
static std::string missingBasePython(const fs::path& venv) {
    std::string cfg;
    if (!readFile(S(venv / "pyvenv.cfg"), cfg)) return "";
    std::stringstream in(cfg);
    std::string home;
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("home", 0) != 0) continue;
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        home = line.substr(eq + 1);
        while (!home.empty() && (home.front() == ' ' || home.front() == '\t')) home.erase(home.begin());
        while (!home.empty() && (home.back() == ' ' || home.back() == '\t')) home.pop_back();
    }
    if (home.empty()) return "";
    std::error_code ec;
#ifdef _WIN32
    if (fs::exists(P(home) / "python.exe", ec)) return "";
#else
    if (fs::is_directory(P(home), ec)) return "";
#endif
    return "the ML environment's Python isn't on this machine (it was at " + home +
           "). The ML home was set up by an older Welder, which kept Python in your user profile. On the machine with "
           "internet, run Set up ML once more with this version (it moves Python into the ML home), then copy the ML home again.";
}

int repairEnvironments() {
    const fs::path h = P(home());
    static std::mutex m;
    static std::map<std::string, double> done;  // once a minute per ML home at most
    {
        std::lock_guard<std::mutex> l(m);
        double& t = done[S(h)];
        if (nowSeconds() - t < 60) return 0;
        t = nowSeconds();
    }
    std::error_code ec;
    if (!fs::is_directory(h / "python", ec)) return 0;
    int n = 0;
    for (const char* v : {"venv", "venv-splat", "venv-corridorkey", "venv-geogen", "venv-directml"})
        if (fs::exists(h / v / "pyvenv.cfg", ec) && repairVenv(h / v, h / "python")) ++n;
    return n;
}

bool offline() {
    if (const char* e = std::getenv("STRATA_ML_OFFLINE"); e && *e) {
        std::string v = e;
        std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char)std::tolower(c); });
        if (v == "1" || v == "true" || v == "yes" || v == "on") return true;
    }
    return exists(S(P(home()) / "offline"));
}

void setOffline(bool on) {
    std::error_code ec;
    const fs::path f = P(home()) / "offline";
    if (on) {
        fs::create_directories(P(home()), ec);
        std::ofstream(f) << "Welder's ML worker doesn't use the network while this file is here (offline mode).\n";
    } else
        fs::remove(f, ec);
}

std::string pythonPath() {
    if (const char* e = std::getenv("STRATA_ML_PYTHON"); e && *e) return e;
    repairEnvironments();
#ifdef _WIN32
    std::string p = S(P(home()) / "venv" / "Scripts" / "python.exe");
#else
    std::string p = S(P(home()) / "venv" / "bin" / "python");
#endif
    return exists(p) ? p : "";
}

std::string splatPythonPath() {
    if (const char* e = std::getenv("STRATA_ML_SPLAT_PYTHON"); e && *e) return e;
    repairEnvironments();
#ifdef _WIN32
    std::string p = S(P(home()) / "venv-splat" / "Scripts" / "python.exe");
#else
    std::string p = S(P(home()) / "venv-splat" / "bin" / "python");
#endif
    return exists(p) ? p : "";
}

// ------------------------------------------------------------ registry
const json& registry() {
    static std::mutex m;
    static json reg;
    static bool loaded = false;
    std::lock_guard<std::mutex> l(m);
    if (!loaded) {
        std::string d = packageDir();
        if (!d.empty()) reg = readJson(S(P(d) / "strata_ml" / "models.json"));
        if (!reg.is_object()) reg = json::object();
        if (!d.empty()) loaded = true;  // retry until the package is found
    }
    return reg;
}

// ------------------------------------------------------------ where models live
// Downloads go to <models folder>/<id>: <ml home>/models, or the folder picked in
// Preferences > ML models (model_paths.json, which can also name a folder for one
// model and more folders to look in). Models installed by hand go there too, or in
// the Welder folder's models/<id> (installDir), or a folder named in STRATA_ML_MODELS (several separated by ';' on Windows, ':' elsewhere). The
// worker gets the same list through <ml home>/model_dirs.json.
std::string installDir() {
    std::string app;
    {
        std::lock_guard<std::mutex> l(gM);
        app = gAppDir;
    }
    if (const char* e = std::getenv("STRATA_ML_INSTALL_DIR"); e && *e) return e;
    if (app.empty()) return S(P(home()) / "models");
#if defined(__APPLE__)
    // inside Welder.app nothing may be written (it would break the app's signature): the user's folder
    if (app.find(".app/Contents/") != std::string::npos) return S(P(home()) / "models");
#endif
    return S(fs::weakly_canonical(P(app) / ".." / "models"));
}

namespace {
std::string homeModels() { return S(P(home()) / "models"); }

bool sameFolder(const fs::path& a, const fs::path& b) {
    std::error_code ec;
    if (fs::equivalent(a, b, ec) && !ec) return true;
    return a.lexically_normal() == b.lexically_normal();
}

// A folder as typed or picked: no quotes (Windows' "Copy as path"), spaces or slashes around it.
std::string cleanFolder(std::string s) {
    auto drop = [](char c) { return c == ' ' || c == '\t' || c == '"' || c == '\r' || c == '\n'; };
    while (!s.empty() && drop(s.back())) s.pop_back();
    while (!s.empty() && drop(s.front())) s.erase(s.begin());
    while (s.size() > 1 && (s.back() == '/' || s.back() == '\\') && s[s.size() - 2] != ':') s.pop_back();
    return s;
}

std::mutex gPathsM;
struct PathsCache {
    std::string file;  // (tests change the home)
    fs::file_time_type when{};
    uintmax_t size = 0;
    ModelPaths paths;
};
PathsCache gPaths;

std::mutex gLocM;
std::map<std::string, std::pair<std::chrono::steady_clock::time_point, std::string>> gLoc;  // modelLocation's answers
void forgetImageGenScan();
}  // namespace

ModelPaths modelPaths() {
    const std::string file = S(P(home()) / "model_paths.json");
    std::error_code ec, ec2;
    const auto when = fs::last_write_time(P(file), ec);  // (another Welder may change it)
    const uintmax_t size = fs::file_size(P(file), ec2);
    std::lock_guard<std::mutex> l(gPathsM);
    if (ec || ec2) {
        gPaths = {};
        return {};
    }
    if (gPaths.file == file && gPaths.when == when && gPaths.size == size) return gPaths.paths;
    ModelPaths p;
    const json j = readJson(file);
    if (j.is_object()) {
        if (j.contains("dir") && j["dir"].is_string()) p.dir = cleanFolder(j["dir"]);
        if (j.contains("search") && j["search"].is_array())
            for (auto& x : j["search"])
                if (x.is_string() && !cleanFolder(x).empty()) p.search.push_back(cleanFolder(x));
        if (j.contains("models") && j["models"].is_object())
            for (auto& [id, x] : j["models"].items())
                if (x.is_string() && !cleanFolder(x).empty()) p.models[id] = cleanFolder(x);
    }
    gPaths = {file, when, size, p};
    return p;
}

bool setModelPaths(const ModelPaths& in) {
    ModelPaths p;
    p.dir = cleanFolder(in.dir);
    if (!p.dir.empty() && sameFolder(P(p.dir), P(homeModels()))) p.dir.clear();
    for (auto& s : in.search)
        if (const std::string c = cleanFolder(s); !c.empty() && std::find(p.search.begin(), p.search.end(), c) == p.search.end())
            p.search.push_back(c);
    for (auto& [id, s] : in.models)
        if (const std::string c = cleanFolder(s); !c.empty()) p.models[id] = c;
    std::error_code ec;
    fs::create_directories(P(home()), ec);
    const std::string file = S(P(home()) / "model_paths.json");
    bool ok = true;
    if (p == ModelPaths{}) fs::remove(P(file), ec);
    else ok = writeFileAtomic(file, json{{"dir", p.dir}, {"search", p.search}, {"models", p.models}}.dump(1));
    {
        std::lock_guard<std::mutex> l(gPathsM);
        gPaths = {};
    }
    {
        std::lock_guard<std::mutex> l(gLocM);
        gLoc.clear();
    }
    forgetImageGenScan();
    writeModelDirs();  // a worker that's running reads it for each job
    return ok;
}

std::string modelsDir() {
    const std::string d = modelPaths().dir;
    return d.empty() ? homeModels() : d;
}

std::vector<std::string> modelDirs() {
    const ModelPaths mp = modelPaths();
    std::vector<std::string> d;
    if (!mp.dir.empty()) d.push_back(mp.dir);
    d.push_back(homeModels());
    d.push_back(installDir());
    d.insert(d.end(), mp.search.begin(), mp.search.end());
    if (const char* e = std::getenv("STRATA_ML_MODELS"); e && *e) {
#ifdef _WIN32
        const char sep = ';';
#else
        const char sep = ':';
#endif
        std::string s = e;
        size_t a = 0;
        while (a <= s.size()) {
            size_t b = s.find(sep, a);
            if (b == std::string::npos) b = s.size();
            if (b > a) d.push_back(s.substr(a, b - a));
            a = b + 1;
        }
    }
    std::vector<std::string> out;
    for (auto& x : d)
        if (std::find(out.begin(), out.end(), x) == out.end()) out.push_back(x);
    return out;
}

void writeModelDirs(bool keepJobs) {
    std::error_code ec;
    fs::create_directories(P(home()), ec);
    const ModelPaths mp = modelPaths();
    std::vector<std::string> d = modelDirs();
    // the worker knows <home>/models, and gets the models folder on its own
    d.erase(std::remove_if(d.begin(), d.end(), [&](const std::string& x) { return x == homeModels() || x == mp.dir; }), d.end());
    std::string jobs = jobsDir();
    if (keepJobs)
        if (json old = readJson(S(P(home()) / "model_dirs.json")); old.is_object()) jobs = old.value("jobs", jobs);
    json j = {{"dirs", d}, {"jobs", jobs}, {"models_dir", mp.dir}, {"paths", mp.models}};
    std::string cur;
    if (readFile(S(P(home()) / "model_dirs.json"), cur) && cur == j.dump(1)) return;
    writeFileAtomic(S(P(home()) / "model_dirs.json"), j.dump(1));
}

namespace {
// A file of the model in `dir`: at its path in the repo, or anywhere below by name.
std::string findFile(const fs::path& dir, const std::string& rel) {
    std::error_code ec;
    fs::path exact = dir / P(rel);
    if (fs::exists(exact, ec)) return S(exact);
    const std::string name = S(P(rel).filename());
    for (auto it = fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (it.depth() > 3) it.disable_recursion_pending();
        if (it->is_regular_file(ec) && S(it->path().filename()) == name) return S(it->path());
    }
    return "";
}
// A model folder a download is still filling, or that one left half done: Welder's .downloading
// marker, or Hugging Face's *.incomplete files. A Diffusers snapshot's small index files arrive first
// and alone made a 20 GB model look installed seconds into its download (#152).
bool downloadUnfinished(const fs::path& d) {
    std::error_code ec;
    if (fs::exists(d / ".downloading", ec)) return true;
    const fs::path part = d / ".cache" / "huggingface" / "download";
    if (!fs::is_directory(part, ec)) return false;
    for (auto it = fs::recursive_directory_iterator(part, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::recursive_directory_iterator(); it.increment(ec))
        if (it->path().extension() == ".incomplete") return true;
    return false;
}
}  // namespace

namespace {
json modelInfo(const std::string& id) {
    const json& r = registry();
    return r.contains("models") && r["models"].contains(id) ? r["models"][id] : json::object();
}

// Whether the finished-download marker in `d` is this model's: a folder the user picked for one model may
// hold another's download.
bool completeFor(const fs::path& d, const std::string& id, const json& info) {
    std::error_code ec;
    if (!fs::exists(d / ".complete", ec)) return false;
    if (S(d.filename()) == id) return true;
    const json j = readJson(S(d / ".complete"));
    if (!j.is_object()) return false;
    if (j.contains("model")) return j["model"] == json(id);
    return j.contains("repo") && j["repo"] == info.value("repo", json());
}

// A model that is code and weights together lists its "parts": {pattern: what it is}, the pattern "*.pth"
// (such a file anywhere inside) or "configs/*.py" (one in a folder of that name). What of them d hasn't got.
std::vector<std::string> partsMissing(const fs::path& d, const json& info) {
    std::vector<std::string> out;
    const json parts = info.value("parts", json::object());
    std::vector<std::pair<std::string, std::string>> have;  // folder name, extension
    std::error_code ec;
    for (fs::recursive_directory_iterator it(d, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end; it.increment(ec)) {
        if (it.depth() >= 4) it.disable_recursion_pending();
        if (it->is_regular_file(ec)) have.push_back({S(it->path().parent_path().filename()), S(it->path().extension())});
    }
    for (auto& [pat, what] : parts.items()) {
        const size_t cut = pat.rfind('/');
        const std::string folder = cut == std::string::npos ? "" : pat.substr(0, cut), ext = pat.substr(pat.rfind('.'));
        if (std::none_of(have.begin(), have.end(), [&](auto& h) { return h.second == ext && (folder.empty() || h.first == folder); }))
            out.push_back(what.is_string() ? what.get<std::string>() : pat);
    }
    return out;
}

// The ready model in folder d ("" = not there, or not whole). `own`: d is the model's own folder
// (<models>/<id>); a folder the user picked may hold other models too, so its subfolders don't count.
std::string readyIn(const fs::path& d, const std::string& id, const json& info, bool own) {
    std::error_code ec;
    if (!fs::is_directory(d, ec)) return "";
    if (completeFor(d, id, info)) return S(d);
    if (downloadUnfinished(d)) return "";  // still downloading, or a download left half done (#152)
    if (info.value("snapshot", false)) {  // a Hugging Face model folder: config.json, or a Diffusers index
        auto marked = [&](const fs::path& x) {
            return fs::exists(x / "config.json", ec) || fs::exists(x / "model_index.json", ec) ||
                   fs::exists(x / "modular_model_index.json", ec);
        };
        if (marked(d)) return S(d);
        if (own)
            for (auto& e : fs::directory_iterator(d, ec))
                if (e.is_directory(ec) && marked(e.path())) return S(e.path());
        return "";
    }
    if (info.contains("parts")) return own && partsMissing(d, info).empty() ? S(d) : "";
    const json files = info.value("files", json::array());
    if (files.empty()) return "";
    for (auto& f : files)
        if (!f.is_string() || findFile(d, f.get<std::string>()).empty()) return "";
    return S(d);
}

std::string lower(std::string s) {
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// A weights file whose name alone says which model it is (not model.safetensors, config.json ...).
bool tellingName(const std::string& rel) {
    const fs::path p = P(rel);
    const std::string ext = lower(S(p.extension())), stem = lower(S(p.stem()));
    if (ext != ".safetensors" && ext != ".pt" && ext != ".pth" && ext != ".ckpt" && ext != ".onnx") return false;
    for (const char* g : {"model", "pytorch_model", "diffusion_pytorch_model", "encoder_model", "decoder_model", "vision_encoder",
                          "embed_tokens"})
        if (stem == g) return false;
    return true;
}
}  // namespace

std::string findModel(const std::string& id) {
    const json info = modelInfo(id);
    const ModelPaths mp = modelPaths();
    if (auto it = mp.models.find(id); it != mp.models.end()) {
        for (const auto& [d, own] : {std::pair<fs::path, bool>{P(it->second) / P(id), true}, {P(it->second), false}})
            if (std::string r = readyIn(d, id, info, own); !r.empty()) return r;
    }
    for (auto& base : modelDirs())
        if (std::string r = readyIn(P(base) / P(id), id, info, true); !r.empty()) return r;
    return "";
}

// The worker works out the same folder (JobContext.model_dir in ml/strata_ml/util.py).
std::string modelTarget(const std::string& id) {
    const ModelPaths mp = modelPaths();
    auto it = mp.models.find(id);
    if (it == mp.models.end()) return S(P(modelsDir()) / P(id));
    // the picked folder itself when it's empty, new or already this model's; else a folder inside it, so
    // its files and markers don't mix with what's there
    const fs::path d = P(it->second);
    std::error_code ec;
    if (S(d.filename()) == id || !fs::exists(d, ec) || fs::is_empty(d, ec)) return S(d);
    for (const char* mark : {".complete", ".downloading"}) {
        const json j = readJson(S(d / mark));
        if (j.is_object() && j.contains("model") && j["model"] == json(id)) return S(d);
    }
    return S(d / P(id));
}

std::map<std::string, std::string> findModelsIn(const std::string& rootS, const std::string& only) {
    std::map<std::string, std::string> out;
    const fs::path root = P(cleanFolder(rootS));
    std::error_code ec;
    const json& reg = registry();
    if (!fs::is_directory(root, ec) || !reg.contains("models")) return out;
    std::map<std::string, std::vector<fs::path>> folders, files;  // lower-case name -> where
    folders[lower(S(root.filename()))].push_back(root);
    std::vector<std::pair<fs::path, int>> stack{{root, 0}};
    size_t seen = 0;
    const size_t kMost = 200000;  // (a whole drive picked by mistake)
    while (!stack.empty() && seen < kMost) {
        auto [dir, depth] = stack.back();
        stack.pop_back();
        std::error_code e1;
        fs::directory_iterator it(dir, fs::directory_options::skip_permission_denied, e1), end;
        for (; !e1 && it != end && seen < kMost; it.increment(e1), ++seen) {
            std::error_code e2;
            const std::string name = S(it->path().filename());
            if (name.empty() || name[0] == '.') continue;
            if (it->is_directory(e2)) {
                if (it->is_symlink(e2)) continue;  // (no loops)
                std::string key = lower(name);
                // Hugging Face's own cache: models--<owner>--<repo>/snapshots/<revision>
                if (key.rfind("models--", 0) == 0) {
                    key = key.substr(key.rfind("--") + 2);
                    for (auto& rev : fs::directory_iterator(it->path() / "snapshots", e2))
                        if (std::error_code e3; rev.is_directory(e3)) folders[key].push_back(rev.path());
                    continue;
                }
                folders[key].push_back(it->path());
                if (depth < 6) stack.push_back({it->path(), depth + 1});
            } else if (tellingName(name)) {
                files[lower(name)].push_back(it->path());
            }
        }
    }
    const std::vector<std::string> bases = modelDirs();
    const bool searched = std::any_of(bases.begin(), bases.end(), [&](const std::string& b) { return sameFolder(P(b), root); });
    for (auto& [id, info] : reg["models"].items()) {
        if (!info.is_object() || (!only.empty() && id != only)) continue;
        if (searched && !readyIn(root / P(id), id, info, true).empty()) continue;  // found there as it is
        std::string repo = info.value("repo", std::string());
        repo = lower(repo.substr(repo.rfind('/') + 1));
        std::string hit;
        for (const std::string& key : {lower(id), repo}) {
            auto f = folders.find(key);
            if (!hit.empty() || key.empty() || f == folders.end()) continue;
            for (auto& d : f->second)
                if (hit = readyIn(d, id, info, d != root); !hit.empty()) break;
        }
        const json want = info.value("files", json::array());
        if (hit.empty() && !want.empty() && !info.value("snapshot", false) &&
            std::all_of(want.begin(), want.end(), [](const json& f) { return f.is_string() && tellingName(f.get<std::string>()); })) {
            // loose files, one folder or several: the folder that holds them all
            fs::path common;
            bool all = true;
            for (auto& f : want) {
                auto at = files.find(lower(S(P(f.get<std::string>()).filename())));
                if (at == files.end()) {
                    all = false;
                    break;
                }
                const fs::path d = at->second.front().parent_path();
                if (common.empty()) common = d;
                while (common != root && std::mismatch(common.begin(), common.end(), d.begin(), d.end()).first != common.end())
                    common = common.parent_path();
            }
            if (all) hit = readyIn(common, id, info, false);
        }
        if (!hit.empty()) out[id] = hit;
    }
    return out;
}

// ------------------------------------------------------------ moving models to the models folder
namespace {
struct Mover {
    std::mutex m;
    MoveState st;
    std::atomic<bool> stop{false};
    std::thread t;
    ~Mover() {  // Welder quits: what's being copied stays where it was
        stop = true;
        if (t.joinable()) t.join();
    }
};
Mover& mover() {
    static Mover m;
    return m;
}

uint64_t treeBytes(const fs::path& d) {
    std::error_code ec;
    uint64_t n = 0;
    for (auto it = fs::recursive_directory_iterator(d, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        std::error_code e2;
        if (it->is_regular_file(e2)) n += (uint64_t)it->file_size(e2);
    }
    return n;
}

// Copies a file, counting into the mover's bytes. "" or what went wrong.
std::string copyFile(const fs::path& from, const fs::path& to, Mover& mv) {
    std::ifstream in(from, std::ios::binary);
    std::ofstream out(to, std::ios::binary | std::ios::trunc);
    if (!in) return "can't read " + S(from);
    if (!out) return "can't write " + S(to);
    std::vector<char> buf(8 << 20);
    uint64_t n = 0;
    while (in) {
        if (mv.stop) return "stopped";
        in.read(buf.data(), (std::streamsize)buf.size());
        const std::streamsize got = in.gcount();
        if (got <= 0) break;
        if (!out.write(buf.data(), got)) return "can't write " + S(to) + " (is the drive full?)";
        n += (uint64_t)got;
        std::lock_guard<std::mutex> l(mv.m);
        mv.st.bytes += (uint64_t)got;
    }
    out.close();
    std::error_code ec;
    const uintmax_t size = fs::file_size(from, ec);
    if (!out || ec || size != n || fs::file_size(to, ec) != n || ec) return "couldn't copy all of " + S(from);
    return "";
}

// One model's folder to `to`. "" or what went wrong; `from` is only deleted once `to` is whole.
std::string moveFolder(const fs::path& from, const fs::path& to, Mover& mv, uint64_t bytes) {
    std::error_code ec;
    if (const fs::path rel = to.lexically_normal().lexically_relative(from.lexically_normal()); !rel.empty() && *rel.begin() != "..")
        return "the models folder is inside " + S(from);
    fs::create_directories(to.parent_path(), ec);
    if (ec) return "can't make " + S(to.parent_path()) + ": " + ec.message();
    if (fs::exists(to, ec)) {
        // in the way: only what "install by hand" or a stopped download left can go
        for (auto& e : fs::directory_iterator(to, ec))
            if (S(e.path().filename()) != "PUT_FILES_HERE.txt") return S(to) + " is already there, with other files in it";
        fs::remove_all(to, ec);
    }
    fs::rename(from, to, ec);  // the same drive: at once
    if (!ec) {
        std::lock_guard<std::mutex> l(mv.m);
        mv.st.bytes += bytes;
        return "";
    }
    if (const auto sp = fs::space(to.parent_path(), ec); !ec && sp.available < bytes) {
        char b[96];
        std::snprintf(b, sizeof(b), "needs %.1f GB, %.1f GB free on ", bytes / 1e9, sp.available / 1e9);
        return b + S(to.parent_path());
    }
    const fs::path tmp = to.parent_path() / P(S(to.filename()) + ".moving");
    fs::remove_all(tmp, ec);  // (one left by a crash)
    std::string err;
    fs::create_directories(tmp, ec);
    if (ec) err = "can't make " + S(tmp) + ": " + ec.message();
    fs::recursive_directory_iterator it(from, ec), end;
    if (err.empty() && ec) err = "can't read " + S(from) + ": " + ec.message();
    for (; err.empty() && it != end; it.increment(ec)) {
        const fs::path dst = tmp / it->path().lexically_relative(from);
        std::error_code e2;
        if (it->is_directory(e2)) fs::create_directories(dst, e2);
        else err = copyFile(it->path(), dst, mv);
        if (err.empty() && e2) err = "can't write " + S(dst) + ": " + e2.message();
    }
    if (err.empty() && ec) err = "can't read all of " + S(from) + ": " + ec.message();
    if (err.empty()) {
        fs::rename(tmp, to, ec);
        if (ec) err = "can't rename " + S(tmp) + ": " + ec.message();
    }
    if (!err.empty()) {
        fs::remove_all(tmp, ec);
        return err;
    }
    fs::remove(from / ".complete", ec);  // (first: a folder only half deleted mustn't look installed)
    fs::remove_all(from, ec);
    if (ec) {
        std::lock_guard<std::mutex> l(mv.m);
        mv.st.error = "copied, but the old " + S(from) + " couldn't be deleted (" + ec.message() + "): delete it yourself";
    }
    return "";
}

struct ToMove {
    std::string id;
    fs::path from;
};
std::vector<ToMove> toMove() {
    std::vector<ToMove> v;
    const ModelPaths mp = modelPaths();
    const json& reg = registry();
    if (mp.dir.empty() || !reg.contains("models")) return v;
    for (auto& [id, info] : reg["models"].items()) {
        if (!info.is_object() || !readyIn(P(mp.dir) / P(id), id, info, true).empty()) continue;
        for (auto& base : {homeModels(), installDir()}) {
            if (sameFolder(P(base), P(mp.dir))) continue;
            const fs::path d = P(base) / P(id);
            std::error_code ec;
            if (fs::is_symlink(d, ec) || readyIn(d, id, info, true).empty()) continue;  // (a link: the user put it there)
            v.push_back({id, d});
            break;
        }
    }
    return v;
}
}  // namespace

std::vector<std::string> modelsToMove() {
    std::vector<std::string> v;
    for (auto& m : toMove()) v.push_back(m.id);
    return v;
}

MoveState moveState() {
    std::lock_guard<std::mutex> l(mover().m);
    return mover().st;
}

void cancelMoveModels() { mover().stop = true; }

void startMoveModels() {
    Mover& mv = mover();
    {
        std::lock_guard<std::mutex> l(mv.m);
        if (mv.st.running) return;
        mv.st = {};
        mv.st.running = true;
    }
    if (mv.t.joinable()) mv.t.join();
    mv.stop = false;
    if (workerInfo().online) stopWorker();  // it keeps loaded models' files open; the next job starts it again
    mv.t = std::thread([&mv] {
        const std::string dest = modelsDir();
        const std::vector<ToMove> v = toMove();
        std::vector<uint64_t> sizes;
        uint64_t total = 0;
        for (auto& m : v) sizes.push_back(treeBytes(m.from)), total += sizes.back();
        {
            std::lock_guard<std::mutex> l(mv.m);
            mv.st.total = total;
        }
        for (size_t i = 0; i < v.size() && !mv.stop; ++i) {
            {
                std::lock_guard<std::mutex> l(mv.m);
                mv.st.model = v[i].id;
            }
            const std::string err = moveFolder(v[i].from, P(dest) / P(v[i].id), mv, sizes[i]);
            std::lock_guard<std::mutex> l(mv.m);
            if (err.empty()) ++mv.st.moved;
            else {
                mv.st.error = mv.stop ? "stopped" : modelLabel(v[i].id) + ": " + err;
                break;
            }
        }
        {
            std::lock_guard<std::mutex> l(gLocM);
            gLoc.clear();
        }
        forgetImageGenScan();
        std::lock_guard<std::mutex> l(mv.m);
        mv.st.running = false;
        mv.st.model.clear();
    });
}

// Cached for a second: panels ask every frame and the answer is a folder scan.
std::string modelLocation(const std::string& id) {
    auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> l(gLocM);
        auto it = gLoc.find(id);
        if (it != gLoc.end() && now - it->second.first < std::chrono::milliseconds(1000)) return it->second.second;
    }
    std::string r = findModel(id);
    std::lock_guard<std::mutex> l(gLocM);
    gLoc[id] = {now, r};
    return r;
}

bool modelReady(const std::string& id) { return !modelLocation(id).empty(); }

std::string handInstallTarget(const std::string& id) {
    const ModelPaths mp = modelPaths();
    if (!mp.dir.empty() || mp.models.count(id)) return modelTarget(id);
    return S(P(installDir()) / P(id));
}

std::string prepareInstallFolder(const std::string& id) {
    const json& r = registry();
    const json info = r.contains("models") && r["models"].contains(id) ? r["models"][id] : json::object();
    fs::path d = P(handInstallTarget(id));
    std::error_code ec;
    fs::create_directories(d, ec);
    if (ec) return "";
    std::string t = "Put the files of " + info.value("label", id) + " in this folder.\n\n";
    if (info.contains("install_note")) {  // not a plain Hugging Face download (CorridorKey)
        writeFileAtomic(S(d / "PUT_FILES_HERE.txt"), t + info.value("install_note", std::string()) + "\n\nWelder shows the model as ready as soon as every file is here.\n");
        return S(d);
    }
    t += "From: https://huggingface.co/" + info.value("repo", std::string()) + "\n";
    if (info.value("gated", false)) t += "(gated: accept the licence on that page while logged in first)\n";
    if (info.value("snapshot", false))
        t += "\nDownload the whole repository (every file, keeping its folders), e.g.\n"
             "  hf download " + info.value("repo", std::string()) + " --local-dir \"<this folder>\"\n";
    else {
        t += "\nFiles (the subfolders are optional: Welder finds each file by name):\n";
        for (auto& f : info.value("files", json::array())) t += "  " + f.get<std::string>() + "\n";
        t += "\nOr: hf download " + info.value("repo", std::string()) + " <file> --local-dir \"<this folder>\"\n";
    }
    t += "\nWelder shows the model as ready as soon as every file is here.\n";
    writeFileAtomic(S(d / "PUT_FILES_HERE.txt"), t);
    return S(d);
}

std::string strayModelFile(const std::string& id) {
    const json& r = registry();
    const json info = r.contains("models") && r["models"].contains(id) ? r["models"][id] : json::object();
    const json files = info.value("files", json::array());
    if (files.empty() || info.value("snapshot", false)) return "";
    std::error_code ec;
    std::vector<fs::path> dirs;
    if (const ModelPaths mp = modelPaths(); mp.models.count(id)) dirs.push_back(P(modelTarget(id)));
    for (auto& base : modelDirs()) dirs.push_back(P(base) / P(id));
    for (const fs::path& d : dirs) {
        if (!fs::is_directory(d, ec) || downloadUnfinished(d)) continue;
        for (auto& e : fs::directory_iterator(d, fs::directory_options::skip_permission_denied, ec)) {
            if (!e.is_regular_file(ec)) continue;
            const std::string name = S(e.path().filename());
            std::string ext = S(e.path().extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return (char)std::tolower(c); });
            if (ext != ".pt" && ext != ".pth" && ext != ".ckpt" && ext != ".bin" && ext != ".onnx" && ext != ".safetensors") continue;
            bool listed = false;
            for (auto& f : files) listed = listed || (f.is_string() && S(P(f.get<std::string>()).filename()) == name);
            if (!listed) return name;
        }
    }
    return "";
}

std::string missingParts(const std::string& id) {
    const json info = modelInfo(id);
    if (!info.contains("parts")) return "";
    const fs::path d = P(handInstallTarget(id));
    std::error_code ec;
    bool any = false;  // (nothing put there yet: no complaint)
    for (auto& e : fs::directory_iterator(d, ec)) any = any || S(e.path().filename()) != "PUT_FILES_HERE.txt";
    std::string out;
    if (any)
        for (auto& m : partsMissing(d, info)) out += (out.empty() ? "" : " and ") + m;
    return out;
}

bool openFolder(const std::string& dir) {
#ifdef _WIN32
    return (INT_PTR)ShellExecuteW(nullptr, L"open", W(dir).c_str(), nullptr, nullptr, SW_SHOWNORMAL) > 32;
#else
    // the full path of the opener: it was started by its bare name with no PATH search, so nothing ever opened (#243)
#ifdef __APPLE__
    const std::vector<std::vector<std::string>> openers = {{"open"}};
#else
    const std::vector<std::vector<std::string>> openers = {{"xdg-open"}, {"gio", "open"}, {"kde-open"}, {"kde-open5"}, {"exo-open"}};
#endif
    for (std::vector<std::string> cmd : openers) {
        cmd[0] = Process::findInPath(cmd[0]);
        if (cmd[0].empty()) continue;
        cmd.push_back(dir);
        std::string err;
        return spawn(cmd, "/dev/null", &err);
    }
    return false;
#endif
}

std::string modelLabel(const std::string& id) {
    const json& r = registry();
    if (r.contains("models") && r["models"].contains(id)) return r["models"][id].value("label", id);
    return id;
}

double modelSizeGB(const std::string& id) {
    const json& r = registry();
    if (r.contains("models") && r["models"].contains(id)) return r["models"][id].value("size_gb", 0.0);
    return 0;
}

std::vector<std::string> icLoraPresets() {
    std::vector<std::string> v;
    const json& r = registry();
    if (r.contains("ic_loras"))
        for (auto& [k, _] : r["ic_loras"].items())
            if (!k.empty() && k[0] != '_') v.push_back(k);
    return v;
}

json icLora(const std::string& preset) {
    const json& r = registry();
    if (r.contains("ic_loras") && r["ic_loras"].contains(preset)) return r["ic_loras"][preset];
    return json::object();
}

std::string hfToken() {
    std::string s;
    readFile(S(P(home()) / "hf_token"), s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

void setHfToken(const std::string& t) {
    std::error_code ec;
    fs::create_directories(P(home()), ec);
    writeFileAtomic(S(P(home()) / "hf_token"), t);
}

// ------------------------------------------------------------ worker
WorkerInfo workerInfo() {
    WorkerInfo w;
    json j = readJson(S(P(home()) / "worker.json"));
    if (!j.is_object()) return w;
    w.age = nowSeconds() - j.value("time", 0.0);
    w.online = w.age < 10;
    if (j.contains("pid") && j["pid"].is_number_integer()) w.pid = j["pid"].get<long long>();
    if (j.contains("loop") && j["loop"].is_number()) w.loopAge = nowSeconds() - j["loop"].get<double>();
    if (j.contains("job") && j["job"].is_string()) w.job = j["job"];
    w.startedByWelder = j.value("started_by_welder", false);
    if (j.contains("code") && j["code"].is_string()) w.code = j["code"];
    if (j.contains("packages")) w.packages = j["packages"];
    if (j.contains("tasks"))
        for (auto& t : j["tasks"])
            if (t.is_string()) w.tasks.push_back(t);
    return w;
}

// When this Welder last started a worker: one that is still loading hasn't written a heartbeat yet, so
// without this a second press of Start (or Generate) started a second worker (#152). The worker also
// refuses to run twice (worker.lock).
static std::atomic<double> gLastLaunch{-1e9};

// The last worker this Welder started, so a worker that dies as it starts can say why (#81: Start did
// nothing, and worker.log was empty because Python's own errors went nowhere).
namespace {
struct Launch {
    long long pid = 0;  // 0: none being watched
#ifdef _WIN32
    HANDLE proc = nullptr;
#endif
    double time = 0;
    std::string log;
    std::uintmax_t logStart = 0;
    std::string problem;  // why the last one stopped as it started ("" = it didn't)
    bool stopAsked = false;  // Stop was pressed after it was started: its ending is no start problem
};
std::mutex gLaunchM;
Launch gLaunch;

void forgetLaunchLocked() {
#ifdef _WIN32
    if (gLaunch.proc) CloseHandle(gLaunch.proc);
    gLaunch.proc = nullptr;
#endif
    gLaunch.pid = 0;
}
}  // namespace

bool launchWorker(std::string* err) {
    if (nowSeconds() - gLastLaunch.load() < 60 && !workerInfo().online) return true;  // still starting
    std::string pkg = packageDir();
    if (pkg.empty()) {
        if (err) *err = "the ml folder (strata_ml_worker.py) is missing next to Welder";
        return false;
    }
    std::string py = pythonPath();
    if (py.empty()) {
        if (err) *err = "the ML environment isn't set up yet: click 'Set up ML'";
        return false;
    }
    std::string h = home();
    std::error_code ec;
    if (std::string why = missingBasePython(P(h) / "venv"); !why.empty()) {  // (#81: nothing happened, and nothing said why)
        if (err) *err = why;
        return false;
    }
    fs::create_directories(P(h), ec);
    writeModelDirs();
    gLastLaunch = nowSeconds();
    std::string script = S(P(pkg) / "strata_ml_worker.py");
    std::string log = S(P(h) / "worker.log");
    std::uintmax_t logStart = fs::file_size(P(log), ec);
    if (ec) logStart = 0, ec.clear();
    long long pid = 0;
#ifdef _WIN32
    std::wstring cmd = L"\"" + W(py) + L"\" \"" + W(script) + L"\" --home \"" + W(h) + L"\" --log \"" + W(log) + L"\" --started-by-welder";
    HANDLE proc = nullptr;
    const bool ok = spawnLogged(cmd, W(log), CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP, err, &proc);
    if (proc) pid = (long long)GetProcessId(proc);
#else
    const bool ok = spawn({py, script, "--home", h, "--log", log, "--started-by-welder"}, log, err, &pid);
#endif
    std::lock_guard<std::mutex> l(gLaunchM);
    forgetLaunchLocked();
    gLaunch.problem.clear();
    if (ok && pid > 0) {
        gLaunch.pid = pid;
        gLaunch.stopAsked = false;
#ifdef _WIN32
        gLaunch.proc = proc;
#endif
        gLaunch.time = nowSeconds();
        gLaunch.log = log;
        gLaunch.logStart = logStart;
    }
#ifdef _WIN32
    else if (proc) CloseHandle(proc);
#endif
    return ok;
}

// Cancels the worker hasn't obeyed yet. It looks at the cancel file between steps, so one stuck inside a
// step (a picture far too big for the card, the whole machine swapping) never sees it, and the only way out
// was the Task Manager (#235). poll() ends its process once it has had gCancelGrace seconds.
namespace {
double gCancelGrace = 15;  // (a job's own subprocess gets 10 of them from subtask.py)
struct PendingCancel {
    std::string job;    // the job to stop ("": the worker as a whole)
    long long pid = 0;  // the worker that had it
    double when = 0;
};
std::mutex gCancelM;
std::atomic<double> gKilledAt{-1e9};  // when poll() last ended a worker
std::vector<PendingCancel> gCancels;

void watchCancel(const std::string& job, long long pid) {
    if (pid <= 0) return;
    std::lock_guard<std::mutex> l(gCancelM);
    for (auto& c : gCancels)
        if (c.job == job && c.pid == pid) return;
    gCancels.push_back({job, pid, nowSeconds()});
}
}  // namespace

void setCancelGrace(double seconds) {
    std::lock_guard<std::mutex> l(gCancelM);
    gCancelGrace = seconds;
}

void stopWorker(bool cancelRunning) {
    {
        std::ofstream f(P(home()) / "stop");
    }
    {
        std::lock_guard<std::mutex> l(gLaunchM);
        if (gLaunch.pid != 0) gLaunch.stopAsked = true;
    }
    if (!cancelRunning) return;
    // the worker reads "stop" between jobs: cancel the one it's running so it gets there
    const WorkerInfo w = workerInfo();
    if (!w.job.empty()) cancelJob(w.job);
    if (w.startedByWelder) watchCancel("", w.pid);
}


bool setupOutdated() {
    static std::mutex m;
    static double when = -1e9;
    static bool last = false;
    std::lock_guard<std::mutex> l(m);
    const double now = nowSeconds();
    if (now - when < 5) return last;
    when = now;
    auto text = [](const std::string& path) {
        std::ifstream f(P(path), std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string s = ss.str();
        s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
        return s;
    };
    const std::string pkg = packageDir();
    if (pkg.empty() || pythonPath().empty() || std::getenv("STRATA_ML_PYTHON")) return last = false;
    const std::string want = text(S(P(pkg) / "requirements.txt"));
    return last = !want.empty() && want != text(S(P(home()) / "requirements-installed.txt"));
}

SetupState setupState() {
    SetupState s;
#ifndef _WIN32  // (Windows runs it in a console window)
    std::string pid;
    if (readFile(S(P(home()) / "setup.pid"), pid)) {
        const long p = std::atol(pid.c_str());
        s.running = p > 0 && (kill((pid_t)p, 0) == 0 || errno == EPERM);
    }
    s.failed = !s.running && exists(S(P(home()) / "setup-failed.txt"));
    if (!s.running && !s.failed) return s;
    s.log = S(P(home()) / "setup.log");
    std::ifstream f(P(s.log), std::ios::binary);
    f.seekg(0, std::ios::end);
    const std::streamoff size = f.tellg();
    f.seekg(std::max<std::streamoff>(0, size - 4096));
    std::string line;
    while (std::getline(f, line))
        if (line.find_first_not_of(" \t\r") != std::string::npos) s.last = line;
#endif
    return s;
}

bool runSetup(std::string* err) {
    if (setupState().running) {
        if (err) *err = "it's already running";
        return false;
    }
    std::string pkg = packageDir();
    if (pkg.empty()) {
        if (err) *err = "the ml folder is missing next to Welder";
        return false;
    }
    std::string h = home();
    std::error_code ec;
    fs::create_directories(P(h), ec);
#ifdef _WIN32
    std::string bat = S(P(pkg) / "setup-ml.bat");
    std::wstring cmd = L"cmd.exe /k \"\"" + W(bat) + L"\" \"" + W(h) + L"\"\"";
    return spawn(cmd, CREATE_NEW_CONSOLE, err);
#else
    std::string sh = S(P(pkg) / "setup-ml.sh");
    return spawn({"/bin/sh", sh, h}, S(P(h) / "setup.log"), err);
#endif
}

// ------------------------------------------------------------ jobs
// Job inputs and results live in the cache folder (ml-jobs); results from
// before that are still found in <ml home>/jobs.
std::string jobsDir() { return S(P(cacheRoot()) / "ml-jobs"); }

namespace {
std::mutex gResultsM;
std::vector<std::string> gResultRoots;       // addResultFolder
std::map<std::string, std::string> gFoundIn;  // job -> its folder in one of them
std::map<std::string, std::chrono::steady_clock::time_point> gNotFound;  // when a job was last looked for in them
}  // namespace

void addResultFolder(const std::string& root) {
    if (root.empty()) return;
    std::lock_guard<std::mutex> l(gResultsM);
    if (std::find(gResultRoots.begin(), gResultRoots.end(), root) == gResultRoots.end()) gResultRoots.push_back(root);
}

std::string jobDir(const std::string& key) {
    std::error_code ec;
    fs::path old = P(home()) / "jobs" / key;
    if (!key.empty() && fs::exists(old / "job.json", ec)) return S(old);
    const fs::path own = P(jobsDir()) / key;
    if (!key.empty()) {
        std::vector<std::string> roots;
        {
            std::lock_guard<std::mutex> l(gResultsM);
            if (auto it = gFoundIn.find(key); it != gFoundIn.end()) return it->second;
            // (a share that's away can take seconds to say so: not on every tile)
            const auto now = std::chrono::steady_clock::now();
            if (auto it = gNotFound.find(key); !gResultRoots.empty() && (it == gNotFound.end() || now - it->second > std::chrono::seconds(5))) {
                gNotFound[key] = now;
                roots = gResultRoots;
            }
        }
        if (!roots.empty() && !fs::exists(own, ec))
            for (auto& r : roots) {
                const fs::path d = P(r) / "ml-jobs" / key;
                if (d == own || !fs::exists(d / "result.json", ec)) continue;
                if (const json st = readJson(S(d / "status.json")); !st.is_object() || st.value("state", "") != "done") continue;
                std::lock_guard<std::mutex> l(gResultsM);
                return gFoundIn[key] = S(d);
            }
    }
    return S(own);
}

JobStatus jobStatus(const std::string& key) {
    JobStatus s;
    if (key.empty()) return s;
    std::string d = jobDir(key);
    json j = readJson(S(P(d) / "status.json"));
    if (j.is_object()) {
        s.state = j.value("state", "");
        s.progress = j.value("progress", 0.0);
        s.message = j.value("message", "");
        if (j.contains("time") && j["time"].is_number()) s.time = j["time"].get<double>();
        if (j.contains("detail") && j["detail"].is_object()) s.detail = j["detail"];
        return s;
    }
    if (exists(S(P(d) / "job.json"))) s.state = "queued";
    return s;
}

std::shared_ptr<const json> jobResult(const std::string& key) {
    static std::mutex m;
    static std::map<std::string, std::shared_ptr<const json>> cache;
    if (key.empty()) return nullptr;
    {
        std::lock_guard<std::mutex> l(m);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
    }
    if (jobStatus(key).state != "done") return nullptr;
    json j = readJson(S(P(jobDir(key)) / "result.json"));
    if (!j.is_object()) return nullptr;
    auto r = std::make_shared<const json>(std::move(j));
    std::lock_guard<std::mutex> l(m);
    cache[key] = r;
    return r;
}

// An idle worker that can't run job `key` (one left running from an older Welder, whose task list predates it).
static bool outdatedFor(const WorkerInfo& w, const std::string& key) {
    if (!w.online || !w.job.empty() || w.tasks.empty()) return false;
    json j = readJson(S(P(jobDir(key)) / "job.json"));
    std::string task = j.is_object() ? j.value("task", std::string()) : "";
    return !task.empty() && std::find(w.tasks.begin(), w.tasks.end(), task) == w.tasks.end();
}

// An idle worker running another Welder's ml folder (or one too old to say which): a Welder unzipped into
// a new folder found the old one's worker still running and gave it its jobs, so fixes in the new
// Python code never ran (an hf_xet crash kept showing its old, unhandled message).
static bool otherCode(const WorkerInfo& w) {
    if (!w.online || !w.job.empty()) return false;
    const std::string mine = packageDir();
    if (mine.empty()) return false;
    if (w.code.empty()) return true;
    std::error_code ec;
    if (fs::equivalent(P(w.code), P(mine), ec)) return false;
    if (!ec) return true;  // both exist and differ
    auto norm = [](const std::string& s) {
        std::string t = S(fs::weakly_canonical(P(s)));
#ifdef _WIN32
        std::transform(t.begin(), t.end(), t.begin(), [](unsigned char c) { return (char)std::tolower(c); });
#endif
        return t;
    };
    return norm(w.code) != norm(mine);
}

// End a worker process that has stopped answering (its heartbeat thread still runs, its main loop doesn't),
// and the processes it started for its jobs, which hold the GPU as much as it does.
static void killWorkerProcess(long long pid) {
    if (pid <= 0) return;
#ifdef _WIN32
    std::vector<DWORD> all{(DWORD)pid};
    if (HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0); snap != INVALID_HANDLE_VALUE) {
        std::vector<std::pair<DWORD, DWORD>> procs;  // (process, its parent)
        PROCESSENTRY32W pe{};
        pe.dwSize = sizeof(pe);
        for (BOOL ok = Process32FirstW(snap, &pe); ok; ok = Process32NextW(snap, &pe))
            procs.push_back({pe.th32ProcessID, pe.th32ParentProcessID});
        CloseHandle(snap);
        // a parent's id can be a dead process's, taken over since: a child is younger than its parent
        auto born = [](DWORD id) {
            ULONGLONG t = 0;
            if (HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, id)) {
                FILETIME c, e, k, u;
                if (GetProcessTimes(h, &c, &e, &k, &u)) t = (ULONGLONG(c.dwHighDateTime) << 32) | c.dwLowDateTime;
                CloseHandle(h);
            }
            return t;
        };
        for (size_t i = 0; i < all.size(); ++i) {
            const ULONGLONG parent = born(all[i]);
            for (auto& [id, up] : procs)
                if (up == all[i] && std::find(all.begin(), all.end(), id) == all.end()) {
                    const ULONGLONG t = born(id);
                    if (parent && t >= parent) all.push_back(id);
                }
        }
    }
    for (DWORD id : all)
        if (HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, id)) {
            TerminateProcess(h, 1);
            CloseHandle(h);
        }
#else
    // one Welder started leads no terminal: it has a process group of its own, with its children in it
    const pid_t group = ::getpgid((pid_t)pid);
    if (group > 1 && group != ::getpgrp() && workerInfo().pid == pid && workerInfo().startedByWelder) ::kill(-group, SIGKILL);
    ::kill((pid_t)pid, SIGKILL);
#endif
    std::error_code ec;
    fs::remove(P(home()) / "worker.json", ec);
}

// Each Welder that uses the worker leaves a file named by its process id in <home>/clients; the last
// one to quit stops the worker, which would otherwise keep its models in memory (tens of GB for LTX)
// after Welder has closed.
static long long selfPid() {
#ifdef _WIN32
    return (long long)GetCurrentProcessId();
#else
    return (long long)::getpid();
#endif
}

static bool pidAlive(long long pid) {
    if (pid <= 0) return false;
#ifdef _WIN32
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)pid);
    if (!h) return GetLastError() == ERROR_ACCESS_DENIED;  // (another user's process: running)
    DWORD code = 0;
    const bool alive = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
    CloseHandle(h);
    return alive;
#else
    if (::kill((pid_t)pid, 0) != 0 && errno != EPERM) return false;
#ifdef __linux__
    // a process that has ended but nobody reaped yet (a zombie: in a container whose first process doesn't
    // reap orphans, the worker's would stay one) still answers kill(0)
    std::ifstream st("/proc/" + std::to_string(pid) + "/stat");
    std::string line;
    if (std::getline(st, line)) {
        const auto rp = line.rfind(')');
        if (rp != std::string::npos && rp + 2 < line.size() && (line[rp + 2] == 'Z' || line[rp + 2] == 'X')) return false;
    }
#endif
    return true;
#endif
}

// Whether `pid` still is a Python process: ids are used again, and what worker.json says may be old.
static bool isPython(long long pid) {
#ifdef _WIN32
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)pid);
    if (!h) return false;
    wchar_t name[2048];
    DWORD n = 2048;
    const bool ok = QueryFullProcessImageNameW(h, 0, name, &n) != 0;
    CloseHandle(h);
    if (!ok) return false;
    std::wstring s(name, n);
    s = s.substr(s.find_last_of(L"\\/") + 1);
    std::transform(s.begin(), s.end(), s.begin(), [](wchar_t c) { return (wchar_t)std::towlower(c); });
    return s.rfind(L"python", 0) == 0;
#elif defined(__linux__)
    std::ifstream f("/proc/" + std::to_string(pid) + "/cmdline", std::ios::binary);
    const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return s.find("strata_ml") != std::string::npos;
#else
    return pidAlive(pid);
#endif
}

void poll() {
    std::vector<PendingCancel> due;
    {
        std::lock_guard<std::mutex> l(gCancelM);
        if (gCancels.empty()) return;
        const WorkerInfo w = workerInfo();
        const double now = nowSeconds();
        for (size_t i = 0; i < gCancels.size();) {
            const PendingCancel& c = gCancels[i];
            const bool over = w.pid != c.pid || !pidAlive(c.pid) || (!c.job.empty() && w.job != c.job);
            if (!over && now - c.when < gCancelGrace) {
                ++i;
                continue;
            }
            if (!over) due.push_back(c);
            gCancels.erase(gCancels.begin() + (std::ptrdiff_t)i);
        }
    }
    for (auto& c : due) {
        const std::string job = workerInfo().job;
        // asked to stop as a whole: only with the job cancelled too (it may be on a new one by now)
        if (!isPython(c.pid) || (!job.empty() && !exists(S(P(jobDir(job)) / "cancel")))) continue;
        killWorkerProcess(c.pid);
        gLastLaunch = -1e9;  // the next job can start a new one right away
        gKilledAt = nowSeconds();
        if (job.empty()) continue;
        std::error_code ec;
        fs::remove(P(home()) / "queue" / (".taken." + job), ec);
        writeFileAtomic(S(P(jobDir(job)) / "status.json"),
                        json{{"state", "cancelled"},
                             {"progress", 0.0},
                             {"message", "cancelled (the ML worker didn't answer, so it was ended)"},
                             {"time", nowSeconds()}}.dump());
    }
}

// The lines worker.log got after `from` (the last `maxLines` of them).
static std::string logLinesSince(const std::string& path, std::uintmax_t from, int maxLines) {
    std::ifstream f(P(path), std::ios::binary);
    if (!f) return "";
    f.seekg(0, std::ios::end);
    const std::streamoff end = f.tellg();
    std::streamoff start = (std::streamoff)from;
    if (start > end) start = 0;  // (the log was replaced)
    if (end - start > 64 * 1024) start = end - 64 * 1024;
    f.seekg(start);
    std::string s((size_t)(end - start), '\0');
    f.read(s.data(), (std::streamsize)s.size());
    s.resize((size_t)f.gcount());
    std::vector<std::string> lines;
    std::stringstream in(s);
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.find_first_not_of(" \t") != std::string::npos) lines.push_back(line);
    }
    std::string out;
    for (size_t i = lines.size() > (size_t)maxLines ? lines.size() - maxLines : 0; i < lines.size(); ++i) out += lines[i] + "\n";
    if (!out.empty()) out.pop_back();
    return out;
}

std::string workerStartProblem() {
    std::lock_guard<std::mutex> l(gLaunchM);
    if (gLaunch.pid == 0) return gLaunch.problem;
    // it wrote a heartbeat after we started it: it started (stopping later isn't a start problem)
    if (const WorkerInfo w = workerInfo(); w.age < 1e8 && nowSeconds() - w.age >= gLaunch.time - 1) {
        forgetLaunchLocked();
        return gLaunch.problem = "";
    }
    long long code = -1;
#ifdef _WIN32
    DWORD c = 0;
    if (!gLaunch.proc || !GetExitCodeProcess(gLaunch.proc, &c) || c == STILL_ACTIVE) return "";
    code = (long long)c;
#else
    if (pidAlive(gLaunch.pid)) return "";
    (void)code;
#endif
    forgetLaunchLocked();
    gLastLaunch = -1e9;  // Start / Generate can try again straight away
    const std::string tail = logLinesSince(gLaunch.log, gLaunch.logStart, 12);
    // Stopped on request, or it got as far as its job loop (the "Welder ML worker ... tasks:" line) and then
    // ended cleanly: it started. A worker stopped soon after Start used to be reported as failing to start,
    // with exit code 0, since it removes its heartbeat file as it ends (#225).
    if (gLaunch.stopAsked || (code == 0 && tail.find("Welder ML worker ") != std::string::npos)) return gLaunch.problem = "";
    std::string msg = "the ML worker stopped as it started";
#ifdef _WIN32
    if (code == (long long)0xC0000135 || code == (long long)0xC000007B)
        msg += " (Windows couldn't load a DLL it needs: install the Microsoft Visual C++ Redistributable, x64, and try again)";
    else if (code >= 0)
        msg += " (exit code " + std::to_string(code) + ")";
#endif
    if (tail.empty())
        msg += ". It printed nothing. Check that " + pythonPath() + " runs from a Command Prompt.";
    else {
        if (tail.find("WinError 126") != std::string::npos || tail.find("DLL load failed") != std::string::npos)
            msg += ". A DLL didn't load: on a new machine, install the Microsoft Visual C++ Redistributable (x64), which PyTorch needs.";
        else if (tail.find("No Python at") != std::string::npos)
            msg += ". The ML environment's Python isn't there: run Set up ML on the machine with internet, then copy the whole ML home again.";
        msg += " Last lines of " + gLaunch.log + ":\n" + tail;
    }
    return gLaunch.problem = msg;
}

static bool gClientRegistered = false;

static void registerClient() {
    if (gClientRegistered) return;
    gClientRegistered = true;
    std::error_code ec;
    fs::create_directories(P(home()) / "clients", ec);
    std::ofstream f(P(home()) / "clients" / std::to_string(selfPid()));
}

void releaseWorker(bool wait) {
    if (!gClientRegistered) return;  // this Welder never used the worker: leave it be
    gClientRegistered = false;
    const fs::path dir = P(home()) / "clients";
    std::error_code ec;
    fs::remove(dir / std::to_string(selfPid()), ec);
    bool others = false;
    for (auto it = fs::directory_iterator(dir, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
        long long pid = 0;
        try {
            pid = std::stoll(it->path().filename().string());
        } catch (...) {
        }
        if (pidAlive(pid)) others = true;
        else fs::remove(it->path(), ec);  // left by a Welder that crashed
        ec.clear();
    }
    if (others) return;
    const WorkerInfo w = workerInfo();
    if (!w.online || !w.startedByWelder) return;  // (one started by hand, e.g. on another machine, keeps running)
    stopWorker(true);
    if (!wait) return;
    // a job holds the GPU until it ends: give it a few seconds to stop at its next check, then end the
    // process, so nothing keeps working on the GPU after Welder has closed (#152)
    for (int i = 0; i < 40 && workerInfo().online; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const WorkerInfo after = workerInfo();
    if (after.online && after.pid == w.pid) killWorkerProcess(w.pid);
}

bool ensureWorkerFor(const std::string& key, std::string* err) {
    static std::mutex m;
    static double lastLaunch = -1e9, lastStop = -1e9;
    std::lock_guard<std::mutex> l(m);
    registerClient();
    const double now = nowSeconds();
    if (gKilledAt.load() > lastLaunch) lastLaunch = -1e9;  // (the one it started is gone: no minute's wait for it)
    WorkerInfo w = workerInfo();
    // Online but idle, with its main loop stuck for a while: it will never take the queued job
    // (#87: jobs sat on "waiting for the worker" until stray python processes were killed).
    if (w.online && w.job.empty() && w.loopAge > 45 && now - lastLaunch > 60) {
        killWorkerProcess(w.pid);
        lastLaunch = now;
        gLastLaunch = -1e9;
        return launchWorker(err);
    }
    if (w.online) {
        static long long stoppedPid = 0;
        const bool replace = outdatedFor(w, key) || otherCode(w);
        if (replace && w.pid > 0 && w.pid == stoppedPid && now - lastStop > 8) {
            killWorkerProcess(w.pid);  // asked to stop and still here: a worker too old to read "stop"
            stoppedPid = 0;
            lastLaunch = now;
            gLastLaunch = -1e9;
            return launchWorker(err);
        }
        if (replace && now - lastStop > 10) {
            stopWorker();
            stoppedPid = w.pid;
            lastStop = now;
            lastLaunch = -1e9;  // relaunch as soon as it has gone
            gLastLaunch = -1e9;
        }
        return true;
    }
    if (now - lastLaunch < 60) {  // a starting worker can take a while to write its first heartbeat
        if (std::string why = workerStartProblem(); !why.empty()) {  // (or it died: say why, try again in a minute)
            if (err) *err = why;
            return false;
        }
        return true;
    }
    lastLaunch = now;
    return launchWorker(err);
}

void queueJob(const std::string& key) {
    // stop an outdated worker before queueing, or it takes the job and fails it as an unknown task (or
    // runs it with another Welder's old code)
    if (const WorkerInfo w = workerInfo(); outdatedFor(w, key) || otherCode(w)) {
        stopWorker();
        for (int i = 0; i < 40 && workerInfo().online; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    writeModelDirs();
    std::error_code ec;
    fs::create_directories(P(home()) / "queue", ec);
    fs::remove(P(jobDir(key)) / "cancel", ec);
    fs::remove(P(jobDir(key)) / "status.json", ec);
    std::ofstream f(P(home()) / "queue" / key);
}

void cancelJob(const std::string& key) {
    if (key.empty()) return;
    std::ofstream f(P(jobDir(key)) / "cancel");
    // not started yet: take it off the queue and mark it
    if (jobStatus(key).state == "queued") {
        std::error_code ec;
        fs::remove(P(home()) / "queue" / key, ec);
        writeFileAtomic(S(P(jobDir(key)) / "status.json"),
                        json{{"state", "cancelled"}, {"progress", 0.0}, {"message", "cancelled"}}.dump());
        return;
    }
    if (const WorkerInfo w = workerInfo(); w.job == key && w.startedByWelder) watchCancel(key, w.pid);
}

std::string submitSimple(const std::string& task, const json& params, const std::string& key) {
    std::error_code ec;
    std::string d = jobDir(key);
    fs::create_directories(P(d), ec);
    fs::remove(P(d) / "result.json", ec);
    writeFileAtomic(S(P(d) / "job.json"), json{{"task", task}, {"params", params}}.dump());
    queueJob(key);
    return key;
}

void removeJob(const std::string& key) {
    if (key.empty()) return;
    std::error_code ec;
    {
        std::lock_guard<std::mutex> l(gResultsM);  // a farm's copy isn't ours to remove: from here on, our own folder's
        if (gFoundIn.count(key)) gFoundIn[key] = S(P(jobsDir()) / key);
    }
    fs::remove(P(home()) / "queue" / key, ec);
    fs::remove_all(P(jobDir(key)), ec);
}

std::string logTail(const std::string& key, int lines) {
    std::string s;
    if (!readFile(S(P(jobDir(key)) / "log.txt"), s)) return "";
    int n = 0;
    size_t i = s.size();
    while (i > 0) {
        --i;
        if (s[i] == '\n' && i + 1 < s.size() && ++n > lines) {
            ++i;
            break;
        }
    }
    return s.substr(i);
}

// ------------------------------------------------------------ one job on its own
std::unique_ptr<Process> startJobProcess(const std::string& key, const std::string& log, std::string* err) {
    auto fail = [&](const std::string& why) {
        if (err) *err = why;
        return nullptr;
    };
    const std::string pkg = packageDir(), py = pythonPath(), h = home();
    if (pkg.empty()) return fail("the ml folder (strata_ml_worker.py) is missing next to Welder");
    if (py.empty())
        return fail("the ML environment isn't set up on this machine (looked in " + h +
                    "): run Set up ML in Welder here, or name the ML folder with --ml-home or WELDER_ML_HOME");
    if (std::string why = missingBasePython(P(h) / "venv"); !why.empty()) return fail(why);
    writeModelDirs(true);
    std::error_code ec;
    fs::remove(P(jobDir(key)) / "cancel", ec);
    fs::remove(P(jobDir(key)) / "status.json", ec);
    return Process::start({py, S(P(pkg) / "strata_ml_worker.py"), "--home", h, "--job", jobDir(key), "--jobs-dir", jobsDir(),
                           "--parent", std::to_string(selfPid())}, log, err);
}

namespace {

std::string claimDir(const std::string& key) { return S(P(jobsDir()) / (key + ".claim")); }

std::string hostName() {
#ifdef _WIN32
    const char* n = std::getenv("COMPUTERNAME");
    return n && *n ? n : "?";
#else
    char b[256] = "";
    return gethostname(b, sizeof b - 1) == 0 && *b ? b : "?";
#endif
}

// What a live run keeps changing. ownClaim: leave the claim out (it's ours).
std::string beats(const std::string& key, bool ownClaim) {
    std::string all, s;
    const fs::path d = P(jobDir(key));
    for (const fs::path& p : {d / "beat", d / "status.json", P(claimDir(key)) / "beat"}) {
        if (ownClaim && p.parent_path() != d) continue;
        s.clear();
        readFile(S(p), s);
        all += s + "|";
    }
    return all;
}

bool beating(const std::string& key, bool ownClaim) {
    const std::string first = beats(key, ownClaim);
    for (int i = 0; i < 50; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        if (beats(key, ownClaim) != first) return true;
    }
    return false;
}

}  // namespace

bool jobBeating(const std::string& key) { return beating(key, false); }

struct JobClaim::Impl {
    std::string dir;
    std::mutex m;
    std::condition_variable cv;
    bool stop = false;
    std::thread beat;
};

std::unique_ptr<JobClaim> JobClaim::take(const std::string& key, const std::function<void(const std::string&)>& say) {
    const fs::path dir = P(claimDir(key));
    std::error_code ec;
    fs::create_directories(P(jobsDir()), ec);
    std::string said;
    auto tell = [&](const std::string& s) {
        if (s != said) say(said = s);
    };
    for (;;) {
        if (fs::create_directory(dir, ec)) break;  // (one machine only gets true)
        if (ec && !fs::exists(dir)) throw std::runtime_error("can't write in " + jobsDir() + ": " + ec.message());
        std::string who;
        readFile(S(dir / "beat"), who);
        who = who.substr(0, who.find(' '));
        if (said.empty()) tell("this job is marked as running" + (who.empty() ? std::string() : " on " + who) + ": checking");
        if (beating(key, false)) {
            if (fs::exists(dir, ec)) tell("waiting for " + (who.empty() ? std::string("another machine") : who) + ", which is running this job");
            continue;
        }
        // nobody there any more. Renamed first: of two machines that see this, one gets it
        tell("the machine that had this job is gone: taking it over");
        const fs::path old = P(claimDir(key) + "." + hostName() + "." + std::to_string(selfPid()));
        fs::rename(dir, old, ec);
        if (!ec) fs::remove_all(old, ec);
    }
    std::unique_ptr<JobClaim> c(new JobClaim());
    c->d_ = std::make_unique<Impl>();
    Impl* d = c->d_.get();
    d->dir = S(dir);
    d->beat = std::thread([d] {
        std::unique_lock<std::mutex> l(d->m);
        for (int n = 0; !d->stop; ++n) {
            writeFileAtomic(S(P(d->dir) / "beat"), hostName() + " " + std::to_string(selfPid()) + " " + std::to_string(n));
            d->cv.wait_for(l, std::chrono::seconds(5));
        }
    });
    // a worker that an open Welder started has no claim
    while (jobStatus(key).state == "running") {
        tell("this job is marked as running: checking");
        if (!beating(key, true)) break;
        tell("waiting for the Welder that is running this job");
    }
    return c;
}

JobClaim::~JobClaim() {
    if (!d_) return;
    {
        std::lock_guard<std::mutex> l(d_->m);
        d_->stop = true;
    }
    d_->cv.notify_all();
    d_->beat.join();
    std::error_code ec;
    fs::remove_all(P(d_->dir), ec);
}

// ------------------------------------------------------------ npy
bool writeFile(const std::string& path, const std::string& data) { return writeFileAtomic(path, data); }

namespace {
bool writeNpyShape(const std::string& path, const float* data, const std::string& shape, size_t n, bool half) {
    std::string hdr = "{'descr': '" + std::string(half ? "<f2" : "<f4") + "', 'fortran_order': False, 'shape': (" + shape + "), }";
    size_t total = 10 + hdr.size() + 1;
    size_t pad = (64 - total % 64) % 64;
    hdr += std::string(pad, ' ') + "\n";
    std::string out;
    out.reserve(10 + hdr.size() + n * (half ? 2 : 4));
    out += "\x93NUMPY";
    out += (char)1;
    out += (char)0;
    uint16_t hl = (uint16_t)hdr.size();
    out += (char)(hl & 0xff);
    out += (char)(hl >> 8);
    out += hdr;
    if (half) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = toHalf(data[i]);
        out.append((const char*)v.data(), n * 2);
    } else {
        out.append((const char*)data, n * 4);
    }
    return writeFileAtomic(path, out);
}
}  // namespace

bool writeNpy(const std::string& path, const float* data, int w, int h, int c, bool half) {
    return writeNpyShape(path, data, std::to_string(h) + ", " + std::to_string(w) + ", " + std::to_string(c),
                         (size_t)w * h * c, half);
}

bool writeNpy2D(const std::string& path, const float* data, int rows, int cols) {
    return writeNpyShape(path, data, std::to_string(rows) + ", " + std::to_string(cols), (size_t)rows * cols, false);
}

bool readNpy(const std::string& path, NpyImage& o, std::string* err) {
    std::string s;
    if (!readFile(path, s)) {
        if (err) *err = "can't read " + path;
        return false;
    }
    if (s.size() < 10 || s.compare(0, 6, "\x93NUMPY") != 0) {
        if (err) *err = "not a .npy file";
        return false;
    }
    int major = (unsigned char)s[6];
    size_t hl, off;
    if (major == 1) {
        hl = (unsigned char)s[8] | ((size_t)(unsigned char)s[9] << 8);
        off = 10;
    } else {
        hl = (unsigned char)s[8] | ((size_t)(unsigned char)s[9] << 8) | ((size_t)(unsigned char)s[10] << 16) |
             ((size_t)(unsigned char)s[11] << 24);
        off = 12;
    }
    if (off + hl > s.size()) return false;
    std::string hdr = s.substr(off, hl);
    auto field = [&](const std::string& k) {
        size_t p = hdr.find("'" + k + "'");
        if (p == std::string::npos) return std::string();
        p = hdr.find(':', p);
        return hdr.substr(p + 1);
    };
    std::string descr = field("descr");
    size_t q1 = descr.find('\''), q2 = descr.find('\'', q1 + 1);
    descr = descr.substr(q1 + 1, q2 - q1 - 1);
    if (field("fortran_order").find("True") < 6) {
        if (err) *err = "fortran order not supported";
        return false;
    }
    std::string shp = field("shape");
    shp = shp.substr(shp.find('(') + 1, shp.find(')') - shp.find('(') - 1);
    std::vector<long long> dims;
    std::stringstream ss(shp);
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (tok.find_first_of("0123456789") != std::string::npos) dims.push_back(std::stoll(tok));
    if (dims.size() == 2) dims.push_back(1);
    if (dims.size() != 3) {
        if (err) *err = "expected an H x W x C array";
        return false;
    }
    o.h = (int)dims[0];
    o.w = (int)dims[1];
    o.c = (int)dims[2];
    size_t n = (size_t)o.w * o.h * o.c;
    const char* p = s.data() + off + hl;
    size_t avail = s.size() - off - hl;
    o.data.resize(n);
    if (descr == "<f2") {
        if (avail < n * 2) return false;
        static const std::vector<float> table = [] {  // every half there is: several times faster than working each out
            std::vector<float> t(65536);
            for (int i = 0; i < 65536; ++i) t[(size_t)i] = fromHalf((uint16_t)i);
            return t;
        }();
        for (size_t i = 0; i < n; ++i) {
            uint16_t v;
            std::memcpy(&v, p + i * 2, 2);
            o.data[i] = table[v];
        }
    } else if (descr == "<f4") {
        if (avail < n * 4) return false;
        std::memcpy(o.data.data(), p, n * 4);
    } else if (descr == "<f8") {
        if (avail < n * 8) return false;
        for (size_t i = 0; i < n; ++i) {
            double v;
            std::memcpy(&v, p + i * 8, 8);
            o.data[i] = (float)v;
        }
    } else if (descr == "|u1") {
        if (avail < n) return false;
        for (size_t i = 0; i < n; ++i) o.data[i] = (unsigned char)p[i] / 255.0f;
    } else {
        if (err) *err = "unsupported dtype " + descr;
        return false;
    }
    return true;
}

std::shared_ptr<const NpyImage> outputFrame(const std::string& key, const std::string& output, int frame) {
    static std::mutex m;
    static std::list<std::pair<std::string, std::shared_ptr<const NpyImage>>> lru;
    static size_t bytes = 0;
    static std::set<std::string> loading;
    static std::condition_variable loaded;
    const size_t budget = size_t(768) << 20;
    std::string id = key + "/" + output + "/" + std::to_string(frame);
    auto find = [&]() -> std::shared_ptr<const NpyImage> {
        for (auto it = lru.begin(); it != lru.end(); ++it)
            if (it->first == id) {
                lru.splice(lru.begin(), lru, it);
                return it->second;
            }
        return nullptr;
    };
    {
        // A frame's tiles all ask at once, from every thread: one reads the file (100 MB for a 4K frame), the
        // others wait for it. They each read it before, 16 to 32 times over for every frame (#245).
        std::unique_lock<std::mutex> l(m);
        for (;;) {
            if (auto hit = find()) return hit;
            if (loading.insert(id).second) break;
            loaded.wait(l, [&] { return !loading.count(id); });
            // (read, or not there: then this one looks for itself, as the file may have come since)
        }
    }
    struct Done {
        const std::string& id;
        ~Done() {
            {
                std::lock_guard<std::mutex> l(m);
                loading.erase(id);
            }
            loaded.notify_all();
        }
    } done{id};
    auto img = std::make_shared<NpyImage>();
    std::string path = S(P(jobDir(key)) / "out" / (output + "." + std::to_string(frame) + ".npy"));
    if (!readNpy(path, *img)) return nullptr;
    std::lock_guard<std::mutex> l(m);
    lru.emplace_front(id, img);
    bytes += img->data.size() * 4;
    while (bytes > budget && lru.size() > 1) {
        bytes -= lru.back().second->data.size() * 4;
        lru.pop_back();
    }
    return img;
}

std::shared_ptr<const NpyImage> liveFrame(const std::string& key, const std::string& rel) {
    static std::mutex m;
    static std::map<std::string, std::pair<fs::file_time_type, std::shared_ptr<const NpyImage>>> cache;
    if (key.empty()) return nullptr;
    const fs::path path = P(jobDir(key)) / P(rel);
    std::error_code ec;
    auto t = fs::last_write_time(path, ec);
    if (ec) return nullptr;
    const std::string id = key + "/" + rel;
    {
        std::lock_guard<std::mutex> l(m);
        auto it = cache.find(id);
        if (it != cache.end() && it->second.first == t) return it->second.second;
    }
    auto img = std::make_shared<NpyImage>();
    if (!readNpy(S(path), *img)) return nullptr;  // being replaced right now: the next look gets it
    std::lock_guard<std::mutex> l(m);
    if (cache.size() > 32) cache.clear();
    cache[id] = {t, img};
    return img;
}

json jobFile(const std::string& key, const std::string& rel) {
    if (key.empty()) return json();
    return readJson(S(P(jobDir(key)) / P(rel)));
}

// ------------------------------------------------------------ ImageGen models
namespace {

std::vector<std::string> envList(const char* name) {
    std::vector<std::string> out;
    const char* e = std::getenv(name);
    if (!e || !*e) return out;
#ifdef _WIN32
    const char sep = ';';
#else
    const char sep = ':';
#endif
    std::string s = e;
    size_t a = 0;
    while (a <= s.size()) {
        size_t b = s.find(sep, a);
        if (b == std::string::npos) b = s.size();
        if (b > a) out.push_back(s.substr(a, b - a));
        a = b + 1;
    }
    return out;
}

std::vector<std::string> jsonStrings(const json& j, const char* key) {
    std::vector<std::string> v;
    if (j.is_object() && j.contains(key) && j[key].is_array())
        for (auto& x : j[key])
            if (x.is_string() && !x.get<std::string>().empty()) v.push_back(x);
    return v;
}

void addUnique(std::vector<std::string>& v, const std::vector<std::string>& more) {
    for (auto& x : more)
        if (std::find(v.begin(), v.end(), x) == v.end()) v.push_back(x);
}

int64_t mtimeSeconds(const fs::path& p) {
    std::error_code ec;
    auto t = fs::last_write_time(p, ec);
    if (ec) return 0;
    return (int64_t)std::chrono::duration_cast<std::chrono::seconds>(t.time_since_epoch()).count();
}

std::string relName(const fs::path& root, const fs::path& p) {
    std::error_code ec;
    fs::path r = fs::relative(p, root, ec);
    std::string s = S(ec || r.empty() ? p.filename() : r);
    std::replace(s.begin(), s.end(), '\\', '/');
    return s;
}

bool isSafetensors(const fs::path& p) {
    std::string e = S(p.extension());
    for (auto& c : e) c = (char)std::tolower((unsigned char)c);
    return e == ".safetensors" || e == ".sft";
}

// A Diffusers folder's index: model_index.json, or modular_model_index.json (FLUX 3's repos are modular
// pipelines). Empty when the folder has neither.
fs::path diffusersIndex(const fs::path& dir) {
    std::error_code ec;
    for (const char* f : {"model_index.json", "modular_model_index.json"})
        if (fs::exists(dir / f, ec)) return dir / f;
    return {};
}

// The pipeline class a Diffusers folder names. A FLUX 3 folder (its transformer is a Flux3Transformer2DModel)
// is "Flux3..." whatever its index says, so ImageGen can tell it from FLUX.2 by the prefix alone.
std::string diffusersFamily(const fs::path& dir, const fs::path& index) {
    json idx = readJson(S(index));
    std::string fam = idx.is_object() ? idx.value("_class_name", std::string()) : std::string();
    if (fam.rfind("Flux3", 0) != 0) {
        json t = readJson(S(dir / "transformer" / "config.json"));
        if (t.is_object() && t.value("_class_name", std::string()) == "Flux3Transformer2DModel") fam = "Flux3ModularPipeline";
    }
    return fam;
}

// A Hugging Face transformers model folder (config.json naming its architectures), such as FLUX 3's prompt
// upsampler: not a checkpoint, and its weight shards aren't checkpoints either.
bool isTransformersFolder(const fs::path& dir) {
    std::error_code ec;
    if (!fs::exists(dir / "config.json", ec)) return false;
    json c = readJson(S(dir / "config.json"));
    return c.is_object() && c.contains("architectures");
}

// Diffusers folders (not descended into) and single files, at most `depth` levels below each root.
void scanDir(const std::string& root, bool wantFolders, int depth, std::vector<ModelFile>& out) {
    std::error_code ec;
    const fs::path base = P(root);
    if (!fs::is_directory(base, ec)) return;
    std::vector<std::pair<fs::path, int>> stack = {{base, 0}};
    std::vector<ModelFile> folders, files;
    while (!stack.empty()) {
        auto [dir, d] = stack.back();
        stack.pop_back();
        if (const fs::path idx = wantFolders && dir != base ? diffusersIndex(dir) : fs::path(); !idx.empty()) {
            ModelFile m;
            m.name = relName(base, dir);
            m.path = S(dir);
            m.folder = true;
            m.family = diffusersFamily(dir, idx);
            m.mtime = mtimeSeconds(idx);
            folders.push_back(std::move(m));
            continue;
        }
        if (wantFolders && dir != base && isTransformersFolder(dir)) continue;
        fs::directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), endIt;
        for (; !ec && it != endIt; it.increment(ec)) {
            const fs::path& q = it->path();
            const std::string fn = S(q.filename());
            if (fn.empty() || fn[0] == '.') continue;
            std::error_code e2;
            if (it->is_directory(e2)) {
                if (d < depth) stack.emplace_back(q, d + 1);
            } else if (isSafetensors(q)) {
                ModelFile m;
                m.name = relName(base, q);
                m.path = S(q);
                m.size = (uint64_t)it->file_size(e2);
                m.mtime = mtimeSeconds(q);
                files.push_back(std::move(m));
            }
        }
    }
    auto byName = [](const ModelFile& a, const ModelFile& b) { return a.name < b.name; };
    std::sort(folders.begin(), folders.end(), byName);
    std::sort(files.begin(), files.end(), byName);
    out.insert(out.end(), folders.begin(), folders.end());
    out.insert(out.end(), files.begin(), files.end());
}

struct ScanCache {
    std::mutex m;
    double time = -1e9;
    std::vector<ModelFile> ckpts, loras, parts;
};
ScanCache& scanCache() {
    static ScanCache c;
    return c;
}

void forgetImageGenScan() {
    std::lock_guard<std::mutex> l(scanCache().m);
    scanCache().time = -1e9;
}

std::string kindCached(const ModelFile& m);
void rescanIfOld(bool force) {
    auto& c = scanCache();
    {
        std::lock_guard<std::mutex> l(c.m);
        if (!force && nowSeconds() - c.time < 5.0) return;
    }
    ImageGenDirs d = imageGenDirs();
    std::vector<ModelFile> ck, lo;
    auto keepFirst = [](std::vector<ModelFile>& v) {  // the same name in two folders: the first folder wins
        std::vector<ModelFile> out;
        for (auto& m : v)
            if (std::none_of(out.begin(), out.end(), [&](const ModelFile& o) { return o.name == m.name; })) out.push_back(m);
        v.swap(out);
    };
    std::vector<ModelFile> parts;
    for (auto& r : d.checkpoints) {
        scanDir(r, true, 3, ck);
        // ComfyUI's layout: models/{diffusion_models,checkpoints} beside models/{text_encoders,clip,vae}
        std::error_code ec;
        const fs::path root = P(r), up = root.parent_path();
        for (const fs::path& dir : {root / "text_encoders", root / "clip", root / "vae", up / "text_encoders", up / "clip", up / "vae"}) {
            if (!fs::is_directory(dir, ec) || fs::equivalent(dir, root, ec)) continue;
            std::vector<ModelFile> found;
            scanDir(S(dir), false, 2, found);
            for (auto& m : found) {
                m.name = S(dir.filename()) + "/" + m.name;
                m.kind = kindCached(m);
                if (m.kind == "text_encoder" || m.kind == "vae") parts.push_back(m);
            }
        }
    }
    // FLUX models downloaded from ImageGen's Model card (#152): <ml home>/models/<id>, listed by their id
    if (const json& reg = registry(); reg.contains("models") && reg["models"].is_object())
        for (auto& [id, info] : reg["models"].items()) {
            if (!info.is_object() || !info.value("imagegen", false)) continue;
            const std::string where = findModel(id);
            if (where.empty()) continue;
            const fs::path idx = diffusersIndex(P(where));
            if (idx.empty()) continue;
            ModelFile m;
            m.name = id;
            m.path = where;
            m.folder = true;
            m.family = diffusersFamily(P(where), idx);
            m.mtime = mtimeSeconds(idx);
            ck.push_back(std::move(m));
        }
    for (auto& r : d.loras) scanDir(r, false, 4, lo);
    // files in the checkpoints folders: text encoders and VAEs are parts, not checkpoints
    std::vector<ModelFile> keep;
    for (auto& m : ck) {
        if (!m.folder) m.kind = kindCached(m);
        if (m.kind == "text_encoder" || m.kind == "vae") parts.push_back(m);
        else keep.push_back(m);
    }
    ck.swap(keep);
    keepFirst(ck);
    keepFirst(lo);
    keepFirst(parts);
    std::lock_guard<std::mutex> l(c.m);
    c.ckpts.swap(ck);
    c.loras.swap(lo);
    c.parts.swap(parts);
    c.time = nowSeconds();
}

// The kind of each file seen, by path + size + time (headers of big files are read once).
std::string kindCached(const ModelFile& m) {
    static std::mutex km;
    static std::map<std::string, std::pair<std::string, std::string>> cache;  // path -> (stamp, kind)
    {
        std::lock_guard<std::mutex> l(km);
        auto it = cache.find(m.path);
        if (it != cache.end() && it->second.first == m.stamp()) return it->second.second;
    }
    std::string k = safetensorsKind(m.path);
    std::lock_guard<std::mutex> l(km);
    cache[m.path] = {m.stamp(), k};
    return k;
}

std::optional<ModelFile> findIn(const std::vector<ModelFile>& v, const std::string& nameOrPath, bool folders) {
    if (nameOrPath.empty()) return std::nullopt;
    for (auto& m : v)
        if (m.name == nameOrPath || m.path == nameOrPath) return m;
    // an absolute path outside the folders
    std::error_code ec;
    fs::path p = P(nameOrPath);
    if (!p.is_absolute() || !fs::exists(p, ec)) return std::nullopt;
    ModelFile m;
    m.name = nameOrPath;
    m.path = nameOrPath;
    if (fs::is_directory(p, ec)) {
        const fs::path idx = diffusersIndex(p);
        if (!folders || idx.empty()) return std::nullopt;
        m.folder = true;
        m.family = diffusersFamily(p, idx);
        m.mtime = mtimeSeconds(idx);
    } else {
        m.size = (uint64_t)fs::file_size(p, ec);
        m.mtime = mtimeSeconds(p);
    }
    return m;
}

}  // namespace

bool changeHome(const std::string& dirIn, std::string* err) {
    auto fail = [&](const std::string& why) {
        if (err) *err = why;
        return false;
    };
    if (homeFromEnv()) return fail("WELDER_ML_HOME is set, so it decides");
    if (moveState().running) return fail("models are being moved: wait until that's done");
    if (setupState().running) return fail("ML setup is running: wait until it's done");
    const std::string from = home(), dir = cleanFolder(dirIn), to = dir.empty() ? defaultHome() : dir;
    std::error_code ec;
    if (!P(to).is_absolute()) return fail("the ML folder needs its whole path: " + to);
    fs::create_directories(P(to), ec);
    if (ec) return fail("can't use " + to + ": " + ec.message());
    if (!writeFileAtomic(S(P(to) / "write-test.tmp"), "")) return fail("can't write in " + to);
    fs::remove(P(to) / "write-test.tmp", ec);
    if (sameFolder(P(from), P(to))) {
        setPreferredHome(dir);
        return true;
    }
    releaseWorker(false);  // (it reads "stop" in the home it was started for)
    // the old home's own models folder, when it has models in it and is the one in use
    bool models = false;
    for (auto& e : fs::directory_iterator(P(from) / "models", ec))
        if (std::error_code e2; e.is_directory(e2)) models = true;
    for (const char* f : {"model_paths.json", "imagegen_dirs.json", "hf_token", "offline"})
        if (!fs::exists(P(to) / f, ec) && fs::exists(P(from) / f, ec)) fs::copy_file(P(from) / f, P(to) / f, ec);
    setPreferredHome(dir);
    if (models) {
        ModelPaths p = modelPaths();
        const std::string old = S(P(from) / "models");
        if (std::find(p.search.begin(), p.search.end(), old) == p.search.end()) p.search.push_back(old);
        setModelPaths(p);
    } else
        setModelPaths(modelPaths());  // (forgets what was found where, and tells the worker)
    return true;
}

ImageGenDirs imageGenDirsSet() {
    json j = readJson(S(P(home()) / "imagegen_dirs.json"));
    ImageGenDirs d;
    d.checkpoints = jsonStrings(j, "checkpoints");
    d.loras = jsonStrings(j, "loras");
    return d;
}

ImageGenDirs imageGenDirs() {
    ImageGenDirs d = imageGenDirsSet();
    const std::string mine = modelPaths().dir;  // the models folder, laid out as Welder's or as ComfyUI's models/
    if (d.checkpoints.empty()) {
        if (!mine.empty())
            for (const char* sub : {"checkpoints", "diffusion_models", "unet"}) d.checkpoints.push_back(S(P(mine) / sub));
        addUnique(d.checkpoints, {S(P(installDir()) / "checkpoints")});
    }
    if (d.loras.empty()) {
        if (!mine.empty()) d.loras.push_back(S(P(mine) / "loras"));
        addUnique(d.loras, {S(P(installDir()) / "loras")});
    }
    addUnique(d.checkpoints, envList("WELDER_CHECKPOINTS"));
    addUnique(d.loras, envList("WELDER_LORAS"));
    return d;
}

void setImageGenDirs(const ImageGenDirs& d) {
    std::error_code ec;
    fs::create_directories(P(home()), ec);
    writeFileAtomic(S(P(home()) / "imagegen_dirs.json"), json{{"checkpoints", d.checkpoints}, {"loras", d.loras}}.dump(1));
    rescanIfOld(true);
}

std::vector<ModelFile> checkpoints(bool rescan) {
    rescanIfOld(rescan);
    std::lock_guard<std::mutex> l(scanCache().m);
    return scanCache().ckpts;
}

std::vector<ModelFile> loras(bool rescan) {
    rescanIfOld(rescan);
    std::lock_guard<std::mutex> l(scanCache().m);
    return scanCache().loras;
}

std::vector<ModelFile> imageGenComponents(bool rescan) {
    rescanIfOld(rescan);
    std::lock_guard<std::mutex> l(scanCache().m);
    return scanCache().parts;
}

std::string safetensorsKind(const std::string& path) {
    std::ifstream f(P(path), std::ios::binary);
    unsigned char b[8];
    if (!f.read((char*)b, 8)) return "";
    uint64_t n = 0;
    for (int i = 7; i >= 0; --i) n = (n << 8) | b[i];
    if (n < 2 || n > (uint64_t(256) << 20)) return "";
    std::string s((size_t)n, '\0');
    if (!f.read(s.data(), (std::streamsize)n)) return "";
    json h = json::parse(s, nullptr, false);
    if (!h.is_object()) return "";
    bool blocks = false, attn = false, decoder = false;
    for (auto& [k, v] : h.items()) {
        (void)v;
        if (k.find("double_blocks.") != std::string::npos || k.find("single_blocks.") != std::string::npos ||
            k.find("transformer_blocks.") != std::string::npos || k.find("joint_blocks.") != std::string::npos)
            blocks = true;
        else if (k.find("layers.") != std::string::npos && k.find("self_attn.") != std::string::npos)
            attn = true;
        else if (k.find("decoder.conv_in.") != std::string::npos || k.find("decoder.up") != std::string::npos)
            decoder = true;
        if (blocks) break;
    }
    return blocks ? "transformer" : attn ? "text_encoder" : decoder ? "vae" : "";
}

std::optional<ModelFile> findCheckpoint(const std::string& nameOrPath) { return findIn(checkpoints(), nameOrPath, true); }
std::optional<ModelFile> findComponent(const std::string& nameOrPath) { return findIn(imageGenComponents(), nameOrPath, false); }
std::optional<ModelFile> findLora(const std::string& nameOrPath) { return findIn(loras(), nameOrPath, false); }

}  // namespace strata::ml
