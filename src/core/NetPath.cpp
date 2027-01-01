#include "NetPath.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <mutex>

#include "Comp.h"

#ifdef _WIN32
#include <windows.h>
#include <winnetwk.h>
#elif defined(__APPLE__)
#include <sys/mount.h>
#include <sys/param.h>
#else
#include <sys/vfs.h>
#endif

namespace strata::netpath {

namespace {

// Windows' answer for a drive letter. Asking can block for seconds when the drive is slow or
// half-connected, and the editor asks every time it draws a file knob - so each letter's answer
// is kept for a minute (a re-mapped drive is picked up after that).
std::string systemResolveNow(char drive);
std::string systemResolve(char drive) {
    struct Entry {
        std::string root;
        std::chrono::steady_clock::time_point at;
        bool valid = false;
    };
    static std::mutex m;
    static Entry cache[26];
    const int i = std::toupper((unsigned char)drive) - 'A';
    if (i < 0 || i >= 26) return "";
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> l(m);
        if (cache[i].valid && now - cache[i].at < std::chrono::seconds(60)) return cache[i].root;
    }
    std::string r = systemResolveNow(drive);
    std::lock_guard<std::mutex> l(m);
    cache[i] = {r, now, true};
    return r;
}

std::string systemResolveNow(char drive) {
#ifdef _WIN32
    wchar_t local[3] = {(wchar_t)std::toupper((unsigned char)drive), L':', 0};
    wchar_t remote[1024];
    DWORD len = 1024;
    if (WNetGetConnectionW(local, remote, &len) != NO_ERROR) return "";
    const int n = WideCharToMultiByte(CP_UTF8, 0, remote, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return "";
    std::string out((size_t)n - 1, '\0');
    WideCharToMultiByte(CP_UTF8, 0, remote, -1, out.data(), n, nullptr, nullptr);
    return out;
#else
    (void)drive;
    return "";
#endif
}

bool driveLetterPath(const std::string& p) {
    return p.size() >= 2 && std::isalpha((unsigned char)p[0]) && p[1] == ':' && (p.size() == 2 || p[2] == '\\' || p[2] == '/');
}

}  // namespace

namespace {
bool sep(char c) { return c == '\\' || c == '/'; }
// Splits "\\a\b\c" into {"a", "b", "c"}; empty for a path that doesn't start with two slashes.
std::vector<std::string> uncParts(const std::string& p) {
    std::vector<std::string> parts;
    if (p.size() < 3 || !sep(p[0]) || !sep(p[1]) || sep(p[2])) return parts;
    std::string cur;
    for (size_t i = 2; i < p.size(); ++i) {
        if (sep(p[i])) {
            if (!cur.empty()) parts.push_back(cur);
            cur.clear();
        } else {
            cur += p[i];
        }
    }
    if (!cur.empty()) parts.push_back(cur);
    return parts;
}
#ifdef _WIN32
std::wstring wide(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w(n > 0 ? (size_t)n - 1 : 0, L'\0');
    if (n > 1) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
}
std::string narrow(const wchar_t* w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? (size_t)n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}
#endif
}  // namespace

std::string uncServer(const std::string& path) {
    auto parts = uncParts(path);
    return parts.size() == 1 ? parts[0] : std::string();
}

bool isUncShareRoot(const std::string& path) { return uncParts(path).size() == 2; }

std::vector<std::string> listShares(const std::string& server) {
    std::vector<std::string> out;
#ifdef _WIN32
    std::wstring remote = L"\\\\" + wide(server);
    NETRESOURCEW nr{};
    nr.dwScope = RESOURCE_GLOBALNET;
    nr.dwType = RESOURCETYPE_DISK;
    nr.dwUsage = RESOURCEUSAGE_CONTAINER;
    nr.lpRemoteName = remote.data();
    HANDLE h = nullptr;
    if (WNetOpenEnumW(RESOURCE_GLOBALNET, RESOURCETYPE_DISK, 0, &nr, &h) != NO_ERROR) return out;
    std::vector<unsigned char> buf(64 * 1024);
    for (;;) {
        DWORD count = (DWORD)-1, size = (DWORD)buf.size();
        const DWORD r = WNetEnumResourceW(h, &count, buf.data(), &size);
        if (r == ERROR_MORE_DATA) {
            buf.resize((size_t)size * 2);
            continue;
        }
        if (r != NO_ERROR) break;
        auto* res = (NETRESOURCEW*)buf.data();
        for (DWORD i = 0; i < count; ++i) {
            if (!res[i].lpRemoteName) continue;
            std::string name = narrow(res[i].lpRemoteName);
            if (!name.empty() && name.back() == '$') continue;  // hidden / admin shares
            out.push_back(name);
        }
    }
    WNetCloseEnum(h);
#else
    (void)server;
#endif
    return out;
}

bool isDirectory(const std::string& path) {
    if (path.empty()) return false;
    const auto parts = uncParts(path);
    if (parts.size() == 1) return !listShares(parts[0]).empty();
#ifdef _WIN32
    std::wstring w = wide(path);
    if (parts.size() == 2 && !w.empty() && w.back() != L'\\' && w.back() != L'/') w += L'\\';  // a share root needs it
    const DWORD a = GetFileAttributesW(w.c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
#else
    std::error_code ec;
    return std::filesystem::is_directory(std::filesystem::path((const char8_t*)path.c_str()), ec);
#endif
}

std::string genericPath(const std::string& path) {
    std::string s = path;
#ifdef _WIN32
    std::replace(s.begin(), s.end(), '\\', '/');
#endif
    return s;
}

std::string keepUncRoot(const std::string& path, std::string rebuilt) {
    auto sep = [](char c) { return c == '/' || c == '\\'; };
    const bool unc = path.size() > 2 && sep(path[0]) && sep(path[1]) && !sep(path[2]);
    if (unc && !rebuilt.empty() && sep(rebuilt[0]) && !(rebuilt.size() > 1 && sep(rebuilt[1]))) rebuilt.insert(rebuilt.begin(), rebuilt[0]);
    return rebuilt;
}

std::string uncShareOf(const std::string& path) {
    const auto parts = uncParts(path);
    if (parts.size() < 2) return "";
    std::string s = "//" + parts[0] + "/" + parts[1];
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

bool& enabled() {
    static bool on = true;
    return on;
}

Resolver& resolver() {
    static Resolver r = systemResolve;
    return r;
}

std::string toUnc(const std::string& path) {
    if (!driveLetterPath(path) || !resolver()) return path;
    std::string root = resolver()(path[0]);
    if (root.size() < 3 || !((root[0] == '\\' || root[0] == '/') && (root[1] == '\\' || root[1] == '/'))) return path;
    while (!root.empty() && (root.back() == '\\' || root.back() == '/')) root.pop_back();
    std::string rest = path.substr(2);
    // keep the path's own separator style
    const bool forward = rest.find('/') != std::string::npos && rest.find('\\') == std::string::npos;
    for (auto& ch : root) ch = forward ? (ch == '\\' ? '/' : ch) : (ch == '/' ? '\\' : ch);
    if (rest.empty()) rest = forward ? "/" : "\\";
    return root + rest;
}

int convertComp(Comp& c) {
    int changed = 0;
    std::function<void(json&)> walk = [&](json& v) {
        if (v.is_string()) {
            const std::string s = v.get<std::string>();
            const std::string u = toUnc(s);
            if (u != s) {
                v = u;
                ++changed;
            }
        } else if (v.is_array() || v.is_object()) {
            for (auto& e : v) walk(e);
        }
    };
    for (auto& n : c.nodes) {
        const int before = changed;
        walk(n->params.data);
        if (changed != before) n->paramsChanged();
    }
    const std::string pd = toUnc(c.project.projectDir);
    if (pd != c.project.projectDir) c.project.projectDir = pd, ++changed;
    return changed;
}

bool onNetwork(const std::string& path) {
#ifdef _WIN32
    if (!uncShareOf(path).empty()) return true;
    std::error_code ec;
    const std::wstring root = std::filesystem::absolute(std::filesystem::path(reinterpret_cast<const char8_t*>(path.c_str())), ec).root_path().wstring();
    return !root.empty() && GetDriveTypeW(root.c_str()) == DRIVE_REMOTE;
#else
    std::error_code ec;
    std::filesystem::path p = std::filesystem::absolute(path, ec);
    while (!p.empty() && p != p.root_path() && !std::filesystem::exists(p, ec)) p = p.parent_path();
    struct statfs s {};
    if (statfs(p.c_str(), &s) != 0) return false;
#ifdef __APPLE__
    return !(s.f_flags & MNT_LOCAL);
#else
    const auto t = (unsigned long)s.f_type & 0xffffffffUL;
    return t == 0x6969 /* NFS */ || t == 0x517B /* SMB */ || t == 0xFF534D42 /* CIFS */ || t == 0xFE534D42 /* SMB2 */;
#endif
#endif
}

}  // namespace strata::netpath
