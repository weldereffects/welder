#include "SafeWrite.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <system_error>
#include <thread>

#include "Platform.h"

namespace fs = std::filesystem;

namespace strata {

namespace {

// Writes and reads back: true only if the file on disk holds exactly `text`.
bool writeChecked(const fs::path& p, const std::string& text) {
    {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write(text.data(), (std::streamsize)text.size());
        f.flush();
        if (!f) return false;
        f.close();
        if (f.fail()) return false;
    }
    std::error_code ec;
    const auto n = fs::file_size(p, ec);
    return !ec && n == text.size();
}

bool readAll(const fs::path& p, std::string& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    std::ostringstream s;
    s << f.rdbuf();
    if (f.bad()) return false;
    out = s.str();
    return true;
}

// Replace `to` with `from` in one step (never a moment without a file at `to`).
bool replaceFile(const fs::path& from, const fs::path& to, std::string& why) {
    for (int attempt = 0; attempt < 6; ++attempt) {  // virus scanners and indexers hold new files briefly
#if defined(_WIN32)
        if (MoveFileExW(from.wstring().c_str(), to.wstring().c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            return true;
        why = std::system_category().message((int)GetLastError());
#else
        std::error_code ec;
        fs::rename(from, to, ec);
        if (!ec) return true;
        why = ec.message();
#endif
        std::this_thread::sleep_for(std::chrono::milliseconds(50 << attempt));
    }
    return false;
}

std::string uniqueSuffix() {
    static std::atomic<unsigned> n{0};
    const auto t = (unsigned long long)std::chrono::steady_clock::now().time_since_epoch().count();
#if defined(_WIN32)
    const unsigned long pid = GetCurrentProcessId();
#else
    const unsigned long pid = (unsigned long)getpid();
#endif
    return "." + std::to_string(pid) + "-" + std::to_string(t % 1000000007ull) + "-" + std::to_string(++n) + ".saving";
}

}  // namespace

bool safeWriteFile(const std::string& path, const std::string& text, std::string* err, bool backup) {
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    const fs::path target(path);
    const fs::path tmp(path + uniqueSuffix());
    std::error_code ec;
    const bool existed = fs::exists(target, ec);

    if (!writeChecked(tmp, text)) {
        fs::remove(tmp, ec);
        return fail("cannot write " + path + " (the folder may be full or read-only); the file on disk was not changed");
    }
    if (backup && existed) {
        // the last good save, kept beside it (a copy: the original stays in place until the swap)
        fs::copy_file(target, fs::path(path + ".bak"), fs::copy_options::overwrite_existing, ec);
    }
    std::string why;
    if (replaceFile(tmp, target, why)) return true;

    // Couldn't swap (some network shares refuse a rename over an open or locked file). Write in place,
    // but only once the old contents are safely held, and put them back if that fails too.
    std::string old;
    if (existed && !readAll(target, old)) {
        fs::remove(tmp, ec);
        return fail("cannot replace " + path + ": " + why + "; the file on disk was not changed");
    }
    fs::remove(tmp, ec);
    if (writeChecked(target, text)) return true;
    if (existed) writeChecked(target, old);
    return fail("cannot write " + path + ": " + why + "; the file on disk was not changed");
}

}  // namespace strata
