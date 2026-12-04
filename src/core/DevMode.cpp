#include "DevMode.h"

#include "Brand.h"
#include "Process.h"
#include "Sha256.h"
#include "Update.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <wincrypt.h>
#endif

namespace fs = std::filesystem;
using nlohmann::json;

namespace strata::devmode {

namespace {

std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

std::string trim(std::string s) {
    while (!s.empty() && std::isspace((unsigned char)s.back())) s.pop_back();
    size_t i = 0;
    while (i < s.size() && std::isspace((unsigned char)s[i])) ++i;
    return s.substr(i);
}

bool allDigits(const std::string& s) {
    return !s.empty() && s.size() <= 9 && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c); });
}

bool allHex(const std::string& s) {
    return std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isxdigit(c); });
}

std::string slurp(const fs::path& f) {
    std::ifstream in(f, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

bool spit(const fs::path& f, const std::string& text) {
    std::error_code ec;
    fs::create_directories(f.parent_path(), ec);
    std::ofstream out(f, std::ios::binary | std::ios::trunc);
    out << text;
    return (bool)out;
}

fs::path P(const std::string& s) { return fs::path(std::u8string(s.begin(), s.end())); }
std::string S(const fs::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

std::string str(const json& o, const char* k) {
    return o.is_object() && o.contains(k) && o[k].is_string() ? o[k].get<std::string>() : std::string();
}

std::string nowText() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%d %H:%M", &tm);
    return buf;
}

std::string stamp() {
    return std::to_string((long long)std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::system_clock::now().time_since_epoch())
                              .count());
}

fs::path devDir(const std::string& root) { return P(root) / ".dev"; }

// A file moved out of the way: renamed (works for a running .exe on Windows), else copied and removed.
bool moveFile(const fs::path& from, const fs::path& to, std::string* err) {
    std::error_code ec;
    fs::create_directories(to.parent_path(), ec);
    fs::remove(to, ec);
    fs::rename(from, to, ec);
    if (!ec) return true;
    std::error_code ec2;
    fs::copy_file(from, to, fs::copy_options::overwrite_existing, ec2);
    if (!ec2) fs::remove(from, ec2);
    if (!ec2) return true;
    if (err) *err = "couldn't move " + S(from) + " to " + S(to) + ": " + ec.message();
    return false;
}

bool sameFile(const fs::path& a, const fs::path& b) {
    std::error_code ec;
    if (fs::file_size(a, ec) != fs::file_size(b, ec) || ec) return false;
    std::ifstream x(a, std::ios::binary), y(b, std::ios::binary);
    if (!x || !y) return false;
    std::vector<char> p(1 << 16), q(1 << 16);
    while (x && y) {
        x.read(p.data(), (std::streamsize)p.size());
        y.read(q.data(), (std::streamsize)q.size());
        if (x.gcount() != y.gcount() || std::memcmp(p.data(), q.data(), (size_t)x.gcount()) != 0) return false;
    }
    return x.eof() && y.eof();
}

}  // namespace

bool liveFile(const std::string& rel) {
    for (const char* pre : {"bin/ml/", "docs/", "examples/", "models/", "licenses/", "tools/"})
        if (rel.rfind(pre, 0) == 0) return true;
    if (rel.find('/') == std::string::npos) {  // README, the manual, the .bat files
        const std::string e = lower(S(P(rel).extension()));
        return e == ".md" || e == ".txt" || e == ".html" || e == ".bat";
    }
    return false;
}

namespace {

json toJson(const Installed& in) {
    json j;
    j["source"] = in.source;
    j["sha"] = in.sha;
    j["title"] = in.title;
    j["run_url"] = in.runUrl;
    j["applied_at"] = in.appliedAt;
    j["base_version"] = in.baseVersion;
    j["needs_restart"] = in.needsRestart;
    j["requirements_changed"] = in.requirementsChanged;
    j["files"] = json::array();
    for (const auto& f : in.files) j["files"].push_back({{"path", f.path}, {"original", f.original}});
    return j;
}

bool saveInstalled(const std::string& root, const Installed& in, std::string* err) {
    const fs::path d = devDir(root);
    if (!spit(d / "state.json", toJson(in).dump(2))) {
        if (err) *err = "couldn't write " + S(d / "state.json");
        return false;
    }
#ifdef _WIN32
    spit(d / "revert.bat", revertScript(in));
#endif
    return true;
}

}  // namespace

// ------------------------------------------------------------ sources
std::string Source::label() const {
    switch (kind) {
    case PR: return "PR #" + ref;
    case Main: return "main";
    case Commit: return "commit " + ref.substr(0, 7);
    default: return "";
    }
}

Source parseSource(const std::string& text) {
    Source s;
    std::string t = trim(text);
    // links: .../pull/157, .../pull/157/files, .../commit/<sha>, .../tree/main
    for (const char* key : {"/pull/", "/commit/", "/commits/"}) {
        const size_t at = t.find(key);
        if (at == std::string::npos) continue;
        std::string rest = t.substr(at + std::string(key).size());
        rest = rest.substr(0, rest.find_first_of("/?#"));
        if (std::string(key) == "/pull/") {
            if (allDigits(rest)) s = {Source::PR, std::to_string(std::stol(rest))};
        } else if (rest.size() >= 7 && rest.size() <= 40 && allHex(rest)) {
            s = {Source::Commit, lower(rest)};
        }
        return s;
    }
    std::string l = lower(t);
    if (l == "main" || l == "master" || l == "latest") return {Source::Main, "main"};
    for (const char* pre : {"pr #", "pr#", "pr ", "#"})
        if (l.rfind(pre, 0) == 0) {
            l = trim(l.substr(std::string(pre).size()));
            return allDigits(l) ? Source{Source::PR, std::to_string(std::stol(l))} : Source{};
        }
    if (allDigits(l) && l.size() <= 6) return {Source::PR, std::to_string(std::stol(l))};
    if (l.size() >= 7 && l.size() <= 40 && allHex(l)) return {Source::Commit, l};
    return s;
}

std::string artifactName() {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__)
    return "";  // the Mac is only built for tags and by hand
#else
    return "linux";
#endif
}

std::string installRoot(const std::string& exeDir) {
    if (exeDir.empty()) return "";
    const fs::path bin = P(exeDir);
    if (bin.filename() != "bin") return "";
    std::error_code ec;
    if (!fs::exists(bin / "welder_ui.exe", ec) && !fs::exists(bin / "welder_ui", ec)) return "";
    if (!fs::is_directory(bin / "ml", ec)) return "";  // a build folder has no ml/ beside the program
    return S(bin.parent_path());
}

// ------------------------------------------------------------ GitHub's answers
bool pickRun(const std::string& text, Run& out, std::string* err) {
    json j = json::parse(text, nullptr, false);
    if (!j.is_object() || !j.contains("workflow_runs") || !j["workflow_runs"].is_array()) {
        if (err) *err = j.is_object() && j.contains("message") ? str(j, "message") : "not a list of CI runs";
        return false;
    }
    const json* best = nullptr;
    for (const auto& r : j["workflow_runs"]) {
        if (str(r, "path") != kWorkflow && str(r, "path").rfind(std::string(kWorkflow) + "@", 0) != 0) continue;
        if (!r.contains("id") || !r["id"].is_number_integer()) continue;
        if (!best || r["id"].get<int64_t>() > (*best)["id"].get<int64_t>()) best = &r;
    }
    if (!best) {
        if (err) *err = "GitHub hasn't built this commit (no run of the build workflow)";
        return false;
    }
    out.id = (*best)["id"].get<int64_t>();
    out.status = str(*best, "status");
    out.conclusion = str(*best, "conclusion");
    out.event = str(*best, "event");
    out.htmlUrl = str(*best, "html_url");
    out.created = str(*best, "created_at");
    return true;
}

std::string jobProblem(const std::string& text, const std::string& jobName) {
    json j = json::parse(text, nullptr, false);
    if (!j.is_object() || !j.contains("jobs") || !j["jobs"].is_array()) return "GitHub's list of CI jobs couldn't be read";
    for (const auto& job : j["jobs"]) {
        if (str(job, "name") != jobName) continue;
        const std::string st = str(job, "status"), c = str(job, "conclusion");
        if (st != "completed") return "the " + jobName + " build is still running (" + st + "): try again when it's done";
        if (c == "success") return "";
        return "the " + jobName + " build didn't pass (" + (c.empty() ? "no result" : c) + "), so it isn't offered";
    }
    return "this CI run has no " + jobName + " build";
}

bool pickArtifact(const std::string& text, const std::string& name, Artifact& out, std::string* err) {
    json j = json::parse(text, nullptr, false);
    if (!j.is_object() || !j.contains("artifacts") || !j["artifacts"].is_array()) {
        if (err) *err = "GitHub's list of builds couldn't be read";
        return false;
    }
    for (const auto& a : j["artifacts"]) {
        if (str(a, "name") != name) continue;
        if (a.value("expired", false)) {
            if (err) *err = "this build has expired (GitHub keeps them 90 days)";
            return false;
        }
        out.id = a.value("id", (int64_t)0);
        out.size = a.value("size_in_bytes", (int64_t)0);
        out.url = str(a, "archive_download_url");
        std::string d = lower(str(a, "digest"));
        if (d.rfind("sha256:", 0) == 0) d = d.substr(7);
        out.digest = d.size() == 64 && allHex(d) ? d : "";
        if (out.url.rfind("https://api.github.com/", 0) != 0) {
            if (err) *err = "the build's download link isn't GitHub's";
            return false;
        }
        return true;
    }
    if (err) *err = "this CI run kept no " + name + " build";
    return false;
}

std::string redirectLocation(const std::string& headers) {
    // curl -D writes every answer's headers; the last block is the one that counts
    std::string loc;
    int code = 0;
    std::stringstream in(headers);
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("HTTP/", 0) == 0) {
            const size_t sp = line.find(' ');
            code = sp == std::string::npos ? 0 : std::atoi(line.c_str() + sp + 1);
            loc.clear();
        } else if (lower(line).rfind("location:", 0) == 0) {
            loc = trim(line.substr(9));
        }
    }
    return code >= 300 && code < 400 ? loc : "";
}

std::string downloadRefusal(const std::string& msg, bool authProblem) {
    const std::string l = lower(msg);
    if (l.find("scope") != std::string::npos || l.find("permission") != std::string::npos || l.find("not accessible") != std::string::npos)
        return "GitHub refused the download because the token can't read Actions builds. Remove it and save " +
               std::string(kTokenNeeds) + " (Get a token... opens the fine-grained form). GitHub said: " + msg;
    return "GitHub didn't hand out the download" + (msg.empty() ? std::string() : ": " + msg) +
           (authProblem ? ". Dev mode needs " + std::string(kTokenNeeds) + ": remove the token and save one of those" : "");
}

// ------------------------------------------------------------ comparing
std::vector<Change> diffTrees(const std::string& newRoot, const std::string& root, std::string* err) {
    std::vector<Change> out;
    const fs::path nr = P(newRoot), r = P(root);
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(nr, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        std::string rel = S(it->path().lexically_relative(nr));
#ifdef _WIN32
        std::replace(rel.begin(), rel.end(), '\\', '/');
#endif
        if (rel.empty() || rel.rfind(".dev/", 0) == 0 || rel.rfind("../", 0) == 0) continue;
        if (rel.find("__pycache__/") != std::string::npos) continue;
        const fs::path mine = r / P(rel);
        std::error_code e2;
        if (!fs::exists(mine, e2)) out.push_back({rel, true});
        else if (rel.rfind("models/", 0) == 0) continue;  // the user's: never replaced
        else if (!sameFile(it->path(), mine)) out.push_back({rel, false});
    }
    if (ec && err) *err = "couldn't read " + newRoot + ": " + ec.message();
    std::sort(out.begin(), out.end(), [](const Change& a, const Change& b) { return a.path < b.path; });
    return out;
}

// ------------------------------------------------------------ the record
std::string Installed::label() const {
    return source + (sha.empty() ? "" : " @ " + sha.substr(0, 7));
}

Installed loadInstalled(const std::string& root) {
    Installed in;
    if (root.empty()) return in;
    json j = json::parse(slurp(devDir(root) / "state.json"), nullptr, false);
    if (!j.is_object()) return in;
    in.source = str(j, "source");
    in.sha = str(j, "sha");
    in.title = str(j, "title");
    in.runUrl = str(j, "run_url");
    in.appliedAt = str(j, "applied_at");
    in.baseVersion = str(j, "base_version");
    in.needsRestart = j.value("needs_restart", false);
    in.requirementsChanged = j.value("requirements_changed", false);
    if (j.contains("files") && j["files"].is_array())
        for (const auto& f : j["files"]) {
            const std::string p = str(f, "path");
            if (p.empty() || p.find("..") != std::string::npos || P(p).is_absolute()) continue;
            in.files.push_back({p, f.value("original", false)});
        }
    return in;
}

std::string revertScript(const Installed& in) {
    auto win = [](std::string p) {
        std::replace(p.begin(), p.end(), '/', '\\');
        std::string o;
        for (char c : p) o += c == '%' ? std::string("%%") : std::string(1, c);
        return o;
    };
    std::string s;
    s += "@echo off\r\n";
    s += "rem Puts back the files of Welder " + in.baseVersion + " that dev mode replaced with " + in.label() + ".\r\n";
    s += "rem Made by Welder (Edit > Preferences > Dev mode does the same from inside Welder).\r\n";
    s += "cd /d \"%~dp0..\"\r\n";
    s += "tasklist /fi \"imagename eq welder_ui.exe\" 2>nul | find /i \"welder_ui.exe\" >nul && (echo Close Welder first, then run this again. & pause & exit /b 1)\r\n";
    s += "echo Putting back Welder " + in.baseVersion + "'s files...\r\n";
    for (auto it = in.files.rbegin(); it != in.files.rend(); ++it) {
        const std::string p = win(it->path);
        s += "del /f /q \"" + p + "\" 2>nul\r\n";
        if (it->original) s += "move /y \".dev\\backup\\" + p + "\" \"" + p + "\" >nul\r\n";
    }
    // one line: cmd has read it before .dev (and this file in it) goes
    s += "rmdir /s /q \".dev\" & echo Done: this is Welder " + in.baseVersion + " again. & pause & exit /b 0\r\n";
    return s;
}

// ------------------------------------------------------------ swapping
bool apply(const std::string& root, const std::string& newRoot, const std::vector<Change>& changes, Installed info,
           std::string* err) {
    const fs::path d = devDir(root), r = P(root), nr = P(newRoot);
    const Installed prev = loadInstalled(root);
    info.files = prev.files;
    if (prev.active() && !prev.baseVersion.empty()) info.baseVersion = prev.baseVersion;
    info.appliedAt = nowText();
    info.needsRestart = info.requirementsChanged = false;
    std::map<std::string, size_t> known;
    for (size_t i = 0; i < info.files.size(); ++i) known[info.files[i].path] = i;
    const fs::path trash = d / "trash" / stamp();
    std::string why;
    bool ok = true;
    for (const Change& c : changes) {
        if (c.path.empty() || c.path.find("..") != std::string::npos || P(c.path).is_absolute()) continue;
        const fs::path dst = r / P(c.path), src = nr / P(c.path);
        std::error_code ec;
        const bool had = fs::exists(dst, ec);
        const bool recorded = known.count(c.path) > 0;
        if (had) {
            if (!moveFile(dst, recorded ? trash / P(c.path) : d / "backup" / P(c.path), &why)) {
                ok = false;
                break;
            }
        }
        if (!recorded) {
            known[c.path] = info.files.size();
            info.files.push_back({c.path, had});
        }
        if (!moveFile(src, dst, &why)) {
            ok = false;
            break;
        }
        if (!liveFile(c.path)) info.needsRestart = true;
        const std::string name = S(P(c.path).filename());
        if (c.path.rfind("bin/ml/", 0) == 0 && name.rfind("requirements", 0) == 0) info.requirementsChanged = true;
    }
    std::string e2;
    if (!saveInstalled(root, info, &e2) && ok) {
        ok = false;
        why = e2;
    }
    if (!ok) {
        std::string e3;
        revert(root, &e3);
        if (err) *err = why + (e3.empty() ? " (the release's files were put back)" : "; putting the release's files back: " + e3);
        return false;
    }
    std::error_code ec;
    fs::remove_all(trash, ec);  // fails for files in use: cleanup() at the next start
    return true;
}

bool revert(const std::string& root, std::string* err) {
    const Installed in = loadInstalled(root);
    const fs::path d = devDir(root), r = P(root);
    const fs::path trash = d / "trash" / stamp();
    std::string problems;
    for (auto it = in.files.rbegin(); it != in.files.rend(); ++it) {
        const fs::path dst = r / P(it->path);
        std::error_code ec;
        std::string why;
        if (fs::exists(dst, ec) && !moveFile(dst, trash / P(it->path), &why)) {
            problems += (problems.empty() ? "" : "; ") + why;
            continue;
        }
        if (!it->original) continue;
        const fs::path b = d / "backup" / P(it->path);
        if (!fs::exists(b, ec)) {
            problems += (problems.empty() ? "" : "; ") + std::string("the release's copy of ") + it->path + " is missing";
            continue;
        }
        if (!moveFile(b, dst, &why)) problems += (problems.empty() ? "" : "; ") + why;
    }
    std::error_code ec;
    if (!problems.empty()) {
        if (err) *err = problems;
        return false;
    }
    fs::remove(d / "state.json", ec);
    fs::remove(d / "revert.bat", ec);
    fs::remove_all(d / "backup", ec);
    cleanup(root);
    return true;
}

void cleanup(const std::string& root) {
    if (root.empty()) return;
    const fs::path d = devDir(root);
    std::error_code ec;
    if (!fs::exists(d, ec)) return;
    fs::remove_all(d / "trash", ec);
    fs::remove_all(d / "work", ec);
    if (fs::is_empty(d, ec) && !ec) fs::remove(d, ec);
}

// ------------------------------------------------------------ the token
namespace {
fs::path tokenFile() { return P(brand::configDir()) / "github-token.dat"; }
}  // namespace

bool tokenFromEnv() {
    const char* e = std::getenv("WELDER_GITHUB_TOKEN");
    return e && *e;
}

std::string loadToken() {
    if (tokenFromEnv()) return trim(std::getenv("WELDER_GITHUB_TOKEN"));
    const std::string data = slurp(tokenFile());
    if (data.empty()) return "";
#ifdef _WIN32
    DATA_BLOB in{(DWORD)data.size(), (BYTE*)data.data()}, out{};
    if (!CryptUnprotectData(&in, nullptr, nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out)) return "";
    std::string t((const char*)out.pbData, out.cbData);
    LocalFree(out.pbData);
    return trim(t);
#else
    return trim(data);
#endif
}

bool saveToken(const std::string& token, std::string* err) {
    std::error_code ec;
    const std::string t = trim(token);
    if (t.empty()) {
        fs::remove(tokenFile(), ec);
        return true;
    }
    if (t.find_first_of(" \r\n\t\"") != std::string::npos) {
        if (err) *err = "that doesn't look like a GitHub token";
        return false;
    }
    std::string data = t;
#ifdef _WIN32
    DATA_BLOB in{(DWORD)t.size(), (BYTE*)t.data()}, out{};
    if (!CryptProtectData(&in, L"Welder GitHub token", nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out)) {
        if (err) *err = "Windows couldn't encrypt the token (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    data.assign((const char*)out.pbData, out.cbData);
    LocalFree(out.pbData);
#endif
    if (!spit(tokenFile(), data)) {
        if (err) *err = "couldn't write " + S(tokenFile());
        return false;
    }
#ifndef _WIN32
    fs::permissions(tokenFile(), fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace, ec);
#endif
    return true;
}

// ------------------------------------------------------------ Fetcher
namespace {
std::string gOffline;
}

void Fetcher::setOfflineDir(const std::string& dir) { gOffline = dir; }

Fetcher::~Fetcher() {
    cancel();
    if (thread_.joinable()) thread_.join();
}

void Fetcher::start(const Source& src, const std::string& root, const std::string& version) {
    std::lock_guard<std::mutex> l(m_);
    if (state_ == State::Busy) return;
    if (thread_.joinable()) thread_.join();
    state_ = State::Busy;
    step_ = "Starting...";
    error_.clear();
    newRoot_.clear();
    changes_.clear();
    info_ = {};
    progress_ = -1;
    cancel_ = false;
    thread_ = std::thread(&Fetcher::run, this, src, root, version);
}

void Fetcher::cancel() {
    std::lock_guard<std::mutex> l(m_);
    cancel_ = true;
}

Fetcher::State Fetcher::state() {
    std::lock_guard<std::mutex> l(m_);
    return state_;
}
std::string Fetcher::step() {
    std::lock_guard<std::mutex> l(m_);
    return step_;
}
double Fetcher::progress() {
    std::lock_guard<std::mutex> l(m_);
    return progress_;
}
std::string Fetcher::error() {
    std::lock_guard<std::mutex> l(m_);
    return error_;
}
std::string Fetcher::newRoot() {
    std::lock_guard<std::mutex> l(m_);
    return newRoot_;
}
std::vector<Change> Fetcher::changes() {
    std::lock_guard<std::mutex> l(m_);
    return changes_;
}
Installed Fetcher::info() {
    std::lock_guard<std::mutex> l(m_);
    return info_;
}
void Fetcher::reset() {
    std::lock_guard<std::mutex> l(m_);
    if (state_ != State::Busy) state_ = State::Idle;
}
void Fetcher::setStep(const std::string& s) {
    std::lock_guard<std::mutex> l(m_);
    step_ = s;
}

void Fetcher::run(Source src, std::string root, std::string version) {
    auto fail = [&](const std::string& e) {
        std::lock_guard<std::mutex> l(m_);
        error_ = e;
        progress_ = -1;
        state_ = State::Failed;
    };
    auto cancelled = [&] {
        std::lock_guard<std::mutex> l(m_);
        return cancel_;
    };
    const std::string name = artifactName();
    if (name.empty()) return fail("dev mode needs a platform GitHub builds for every PR (Windows or Linux)");
    if (root.empty()) return fail("Welder isn't running from an unpacked release (bin\\welder_ui next to bin\\ml)");
    if (src.kind == Source::None) return fail("type a PR number, \"main\" or a commit");
    const std::string token = loadToken();
    if (token.empty() && gOffline.empty()) return fail("GitHub asks for a sign-in to download builds: save a token first");
    const std::string curl = gOffline.empty() ? update::curlPath() : "";
    if (curl.empty() && gOffline.empty()) return fail("curl isn't installed, so Welder can't reach GitHub");

    const fs::path work = devDir(root) / "work";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work, ec);
    if (ec) return fail("can't write in " + S(work) + " (" + ec.message() + "): unpack Welder somewhere you can write to");
    const fs::path auth = work / "auth.txt";  // the token in a file, not on curl's command line
    if (!token.empty()) spit(auth, "Authorization: Bearer " + token + "\n");
    struct Wipe {
        fs::path p;
        ~Wipe() {
            std::error_code e;
            fs::remove(p, e);
        }
    } wipeAuth{auth};

    // runs a program to its end (or until cancelled); its output in `log`
    auto runTool = [&](const std::vector<std::string>& args, const fs::path& log, std::string& why) {
        fs::remove(log, ec);
        auto p = Process::start(args, S(log), &why);
        if (!p) return -1;
        while (p->running()) {
            if (cancelled()) {
                p->kill();
                why = "cancelled";
                return -1;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        return p->exitCode();
    };
    const std::string agent = std::string("Welder/") + version;
    auto apiGet = [&](const std::string& path, json& out, std::string& why) {
        if (!gOffline.empty()) {
            std::string f = path;
            for (char& c : f)
                if (c == '/' || c == '?' || c == '=' || c == '&') c = '_';
            out = json::parse(slurp(P(gOffline) / (f + ".json")), nullptr, false);
            if (out.is_discarded()) {
                why = "no offline answer for " + path;
                return false;
            }
            return true;
        }
        const fs::path body = work / "api.json", log = work / "api.log";
        fs::remove(body, ec);
        const int rc = runTool({curl, "-sS", "--max-time", "30", "-A", agent, "-H", "Accept: application/vnd.github+json",
                                "-H", "X-GitHub-Api-Version: 2022-11-28", "-H", "@" + S(auth), "-o", S(body), "-w",
                                "\nHTTP %{http_code}\n", "https://api.github.com/repos/" + std::string(kRepo) + "/" + path},
                               log, why);
        const std::string logText = slurp(log);
        const size_t at = logText.rfind("HTTP ");
        const int code = at == std::string::npos ? 0 : std::atoi(logText.c_str() + at + 5);
        out = json::parse(slurp(body), nullptr, false);
        if (rc == 0 && code == 200 && !out.is_discarded()) return true;
        if (why.empty()) {
            const std::string msg = str(out, "message");
            if (code == 401) why = "GitHub didn't accept the token (it may have expired): remove it and save " + std::string(kTokenNeeds);
            else if (code == 404) why = "GitHub found nothing at " + path;
            else if (code != 0) why = "GitHub answered " + std::to_string(code) + (msg.empty() ? "" : ": " + msg);
            else why = trim(logText.substr(0, at == std::string::npos ? logText.size() : at));
            if (why.empty()) why = "curl failed (exit code " + std::to_string(rc) + ")";
        }
        return false;
    };

    std::string why;
    json j;
    Installed info;
    info.source = src.label();
    info.baseVersion = version;
    // 1. which commit
    setStep("Asking GitHub about " + src.label() + "...");
    if (src.kind == Source::PR) {
        if (!apiGet("pulls/" + src.ref, j, why)) return fail(why);
        const json& head = j.contains("head") ? j["head"] : json();
        const std::string repo = head.is_object() && head.contains("repo") ? str(head["repo"], "full_name") : "";
        if (repo != kRepo)
            return fail("PR #" + src.ref + " comes from " + (repo.empty() ? "a deleted fork" : repo) +
                        ": dev mode only installs branches of " + kRepo);
        info.sha = str(head, "sha");
        info.title = str(j, "title");
    } else {
        if (!apiGet("commits/" + src.ref, j, why)) return fail(why);
        info.sha = str(j, "sha");
        const std::string msg = j.contains("commit") ? str(j["commit"], "message") : "";
        info.title = msg.substr(0, msg.find('\n'));
    }
    if (info.sha.size() != 40 || !allHex(info.sha)) return fail("GitHub's answer has no commit");
    // 2. its CI run and this platform's build
    setStep("Finding the CI build of " + info.sha.substr(0, 7) + "...");
    if (!apiGet("actions/runs?head_sha=" + info.sha + "&per_page=30", j, why)) return fail(why);
    Run run;
    if (!pickRun(j.dump(), run, &why)) return fail(why);
    info.runUrl = run.htmlUrl;
    if (!apiGet("actions/runs/" + std::to_string(run.id) + "/jobs?per_page=50", j, why)) return fail(why);
    if (std::string p = jobProblem(j.dump(), name); !p.empty()) return fail(p);
    if (!apiGet("actions/runs/" + std::to_string(run.id) + "/artifacts?per_page=50", j, why)) return fail(why);
    Artifact art;
    if (!pickArtifact(j.dump(), name, art, &why)) return fail(why);
    if (art.digest.empty()) return fail("GitHub gave no SHA-256 for this build, so it can't be checked");
    if (cancelled()) return fail("cancelled");

    // 3. download: GitHub answers with a short-lived link to its storage, fetched without the token
    const fs::path zip = work / "build.zip";
    if (!gOffline.empty()) {
        fs::copy_file(P(gOffline) / "artifact.zip", zip, fs::copy_options::overwrite_existing, ec);
        if (ec) return fail("no offline artifact.zip");
    } else {
        setStep("Downloading...");
        const fs::path hdr = work / "redirect.txt", body = work / "redirect.body", log = work / "redirect.log";
        const int rc = runTool({curl, "-sS", "--max-time", "60", "-A", agent, "-H", "@" + S(auth), "-D", S(hdr), "-o",
                                S(body), art.url},
                               log, why);
        if (rc != 0) return fail(why.empty() ? "couldn't ask GitHub for the download: " + trim(slurp(log)) : why);
        const std::string headers = slurp(hdr);
        std::string loc = redirectLocation(headers);
        if (loc.empty()) {
            const json e = json::parse(slurp(body), nullptr, false);
            const std::string msg = str(e, "message");
            return fail(downloadRefusal(msg, headers.find(" 401") != std::string::npos ||
                                                 headers.find(" 403") != std::string::npos));
        }
        if (loc.rfind("https://", 0) != 0) return fail("GitHub's download link isn't https");
        const fs::path dlog = work / "download.log";
        fs::remove(dlog, ec);
        auto p = Process::start({curl, "-fsSL", "--max-time", "3600", "-A", agent, "-o", S(zip), loc}, S(dlog), &why);
        if (!p) return fail(why);
        while (p->running()) {
            if (cancelled()) {
                p->kill();
                return fail("cancelled");
            }
            const auto got = fs::exists(zip, ec) ? fs::file_size(zip, ec) : 0;
            {
                std::lock_guard<std::mutex> l(m_);
                progress_ = art.size > 0 ? std::min(1.0, (double)got / (double)art.size) : -1;
                char buf[96];
                std::snprintf(buf, sizeof buf, "Downloading %.0f / %.0f MB...", got / 1e6, art.size / 1e6);
                step_ = buf;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (p->exitCode() != 0) return fail("the download failed: " + trim(slurp(dlog)));
        std::lock_guard<std::mutex> l(m_);
        progress_ = -1;
    }
    // 4. check it
    setStep("Checking the download...");
    const std::string got = Sha256::ofFile(S(zip));
    if (got != art.digest)
        return fail("the download doesn't match GitHub's SHA-256 (got " + got.substr(0, 12) + "..., expected " +
                    art.digest.substr(0, 12) + "...): not installed");
    // 5. unpack: the artifact holds the release archives; the main one is unpacked
    setStep("Unpacking...");
    auto extract = [&](const fs::path& archive, const fs::path& dest) {
        fs::create_directories(dest, ec);
        const bool tgz = lower(S(archive)).size() > 7 && lower(S(archive)).rfind(".tar.gz") == lower(S(archive)).size() - 7;
        std::vector<std::string> args;
#ifdef _WIN32
        std::string tar;
        if (const char* sr = std::getenv("SystemRoot"); sr && *sr) tar = S(P(sr) / "System32" / "tar.exe");
        if (tar.empty() || !fs::exists(P(tar), ec)) tar = Process::findInPath("tar");
        args = {tar, tgz ? "-xzf" : "-xf", S(archive), "-C", S(dest)};
#else
        const std::string unzip = Process::findInPath("unzip");
        if (tgz || unzip.empty()) args = {Process::findInPath("tar"), tgz ? "-xzf" : "-xf", S(archive), "-C", S(dest)};
        else args = {unzip, "-q", "-o", S(archive), "-d", S(dest)};
#endif
        if (args[0].empty()) {
            why = "no tar / unzip to unpack the build with";
            return false;
        }
        const int rc = runTool(args, work / "unpack.log", why);
        if (rc != 0 && why.empty()) why = "couldn't unpack " + S(archive.filename()) + ": " + trim(slurp(work / "unpack.log"));
        return rc == 0;
    };
    const fs::path outer = work / "artifact";
    if (!extract(zip, outer)) return fail(why);
    fs::remove(zip, ec);
    fs::path pkg;
    for (const auto& e : fs::directory_iterator(outer, ec)) {
        const std::string f = lower(S(e.path().filename()));
        if (f.rfind("welder-", 0) != 0 || f.find("-tests.") != std::string::npos) continue;
        if (f.size() > 4 && (f.rfind(".zip") == f.size() - 4 || f.rfind(".tar.gz") == f.size() - 7)) pkg = e.path();
    }
    if (pkg.empty()) return fail("the build has no welder-... package in it");
    const fs::path unpacked = work / "package";
    if (!extract(pkg, unpacked)) return fail(why);
    fs::path newRoot;
    for (const auto& e : fs::directory_iterator(unpacked, ec))
        if (e.is_directory(ec)) newRoot = e.path();
    if (newRoot.empty() || !fs::is_directory(newRoot / "bin", ec)) return fail("the package isn't laid out like Welder");
    // 6. what differs
    setStep("Comparing with this install...");
    std::vector<Change> changes = diffTrees(S(newRoot), root, &why);
    if (!why.empty()) return fail(why);
    for (const Change& c : changes)
        if (!liveFile(c.path)) info.needsRestart = true;
    std::lock_guard<std::mutex> l(m_);
    newRoot_ = S(newRoot);
    changes_ = std::move(changes);
    info_ = std::move(info);
    step_.clear();
    state_ = State::Ready;
}

}  // namespace strata::devmode
