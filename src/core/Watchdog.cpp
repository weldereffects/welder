#include "Watchdog.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "Crash.h"
#include "Platform.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// windows.h first
#include <dbghelp.h>
#include <tlhelp32.h>
#else
#include <dirent.h>
#include <execinfo.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#endif

namespace strata::watchdog {

namespace {

constexpr int kFrames = 48;

int64_t nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string stamp() {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char b[32];
    std::strftime(b, sizeof b, "%Y%m%d-%H%M%S", &tm);
    return b;
}

std::mutex gM;  // settings, the thread, the report path
std::condition_variable gCv;
std::thread gThread;
bool gStop = false;
std::string gDir;
int64_t gLimitMs = 0;
std::atomic<int64_t> gBeat{0};
std::atomic<int> gQuiet{0};
std::string gLast;
std::atomic<int> gReports{0};

// one thread's stack, as return addresses
struct Stack {
    uint64_t id = 0;
    bool watched = false;
    std::string name;
    void* pc[kFrames] = {};
    int n = 0;
    bool blocksSignals = false;  // (Linux: a thread that blocks the stack signal, like some GPU driver threads)
};

#if defined(_WIN32)
DWORD gWatched = 0;

void markWatched() { gWatched = GetCurrentThreadId(); }

using GetThreadDescriptionFn = HRESULT(WINAPI*)(HANDLE, PWSTR*);

std::string threadName(HANDLE h) {
    static auto fn = (GetThreadDescriptionFn)(void*)GetProcAddress(GetModuleHandleA("kernel32.dll"), "GetThreadDescription");
    if (!fn) return {};
    PWSTR w = nullptr;
    std::string r;
    if (SUCCEEDED(fn(h, &w)) && w) {
        char b[128];
        const int k = WideCharToMultiByte(CP_UTF8, 0, w, -1, b, sizeof b, nullptr, nullptr);
        if (k > 1) r.assign(b, (size_t)k - 1);
        LocalFree(w);
    }
    return r;
}

// Each thread, stopped for a moment: its registers, unwound to a list of addresses (no allocation,
// no symbol lookups while it's stopped: it may hold the heap's lock), then let go.
std::vector<Stack> capture() {
    std::vector<Stack> out;
    const DWORD self = GetCurrentThreadId(), pid = GetCurrentProcessId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return out;
    std::vector<DWORD> ids;
    THREADENTRY32 te{};
    te.dwSize = sizeof te;
    for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te))
        if (te.th32OwnerProcessID == pid && te.th32ThreadID != self) ids.push_back(te.th32ThreadID);
    CloseHandle(snap);
    out.reserve(ids.size());
    for (DWORD id : ids) {
        HANDLE h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_LIMITED_INFORMATION, FALSE, id);
        if (!h) continue;
        out.emplace_back();
        Stack& s = out.back();
        s.id = id;
        s.watched = id == gWatched;
        s.name = threadName(h);
        if (SuspendThread(h) != (DWORD)-1) {
            CONTEXT ctx{};
            ctx.ContextFlags = CONTEXT_FULL;
            if (GetThreadContext(h, &ctx)) {
#if defined(_M_X64) || defined(__x86_64__)
                for (int i = 0; i < kFrames && ctx.Rip; ++i) {
                    s.pc[s.n++] = (void*)(uintptr_t)ctx.Rip;
                    DWORD64 base = 0;
                    PRUNTIME_FUNCTION fe = RtlLookupFunctionEntry(ctx.Rip, &base, nullptr);
                    if (!fe) {  // a leaf function: the return address is on top of the stack
                        if (!ctx.Rsp) break;
                        ctx.Rip = *(DWORD64*)(uintptr_t)ctx.Rsp;
                        ctx.Rsp += 8;
                    } else {
                        PVOID data = nullptr;
                        DWORD64 frame = 0;
                        RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, ctx.Rip, fe, &ctx, &data, &frame, nullptr);
                    }
                }
#else
                s.pc[s.n++] = nullptr;
#endif
            }
            ResumeThread(h);
        }
        CloseHandle(h);
    }
    return out;
}

void writeFrames(FILE* f, const Stack& s) {
    static bool symInit = [] {
        SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_FAIL_CRITICAL_ERRORS);
        return SymInitialize(GetCurrentProcess(), nullptr, TRUE) != FALSE;
    }();
    alignas(SYMBOL_INFO) char symBuf[sizeof(SYMBOL_INFO) + 256];
    for (int i = 0; i < s.n; ++i) {
        const DWORD64 a = (DWORD64)(uintptr_t)s.pc[i];
        char mod[MAX_PATH] = "?";
        DWORD64 rva = a;
        HMODULE m = nullptr;
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)(uintptr_t)a, &m) && m) {
            char full[MAX_PATH];
            if (GetModuleFileNameA(m, full, MAX_PATH)) {
                const char* base = std::strrchr(full, '\\');
                std::snprintf(mod, sizeof mod, "%s", base ? base + 1 : full);
            }
            rva = a - (DWORD64)(uintptr_t)m;
        }
        auto* sym = reinterpret_cast<SYMBOL_INFO*>(symBuf);
        std::memset(symBuf, 0, sizeof symBuf);
        sym->SizeOfStruct = sizeof(SYMBOL_INFO);
        sym->MaxNameLen = 255;
        DWORD64 disp = 0;
        const bool named = symInit && SymFromAddr(GetCurrentProcess(), a, &disp, sym);
        std::fprintf(f, "  #%-2d %s+0x%llx%s%s\n", i, mod, (unsigned long long)rva, named ? "  " : "", named ? sym->Name : "");
    }
}
#else
pthread_t gWatchedP{};
std::atomic<long> gWatchedTid{0};

long myTid() {
#if defined(__linux__)
    return (long)syscall(SYS_gettid);
#else
    return 0;
#endif
}

void markWatched() {
    gWatchedP = pthread_self();
    gWatchedTid = myTid();
}

// The signal a thread is asked to note its stack with (it handles it on its own stack).
int stackSignal() {
#if defined(SIGRTMIN)
    return SIGRTMIN + 5;
#else
    return SIGUSR2;
#endif
}

// the thread being asked, and where its answer goes
std::atomic<long> gAskTid{0};
std::atomic<int> gAnswered{0};
void* gPcs[kFrames];
int gPcN = 0;

void onStackSignal(int) {
    const int saved = errno;
    if (myTid() == gAskTid.load() || gAskTid.load() == 0) {
        gPcN = backtrace(gPcs, kFrames);
        gAnswered = 1;
    }
    errno = saved;
}

void installHandler() {
    static bool done = [] {
        void* warm[4];
        backtrace(warm, 4);  // the first call loads the unwinder (it may allocate): not in a signal handler
        struct sigaction sa {};
        sa.sa_handler = onStackSignal;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;  // the threads asked carry on with what they were doing
        sigaction(stackSignal(), &sa, nullptr);
        return true;
    }();
    (void)done;
}

std::string threadName(long tid) {
#if defined(__linux__)
    char p[64];
    std::snprintf(p, sizeof p, "/proc/self/task/%ld/comm", tid);
    if (FILE* f = std::fopen(p, "r")) {
        char b[64] = {};
        const bool ok = std::fgets(b, sizeof b, f) != nullptr;
        std::fclose(f);
        if (ok) {
            std::string s = b;
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
            return s;
        }
    }
#endif
    (void)tid;
    return {};
}

#if defined(__linux__)
// Whether the thread blocks `sig` (its SigBlk mask in /proc): asking it would only wait out the timeout.
bool blocks(long tid, int sig) {
    char p[64];
    std::snprintf(p, sizeof p, "/proc/self/task/%ld/status", tid);
    FILE* f = std::fopen(p, "r");
    if (!f) return false;
    char line[256];
    bool r = false;
    while (std::fgets(line, sizeof line, f))
        if (std::strncmp(line, "SigBlk:", 7) == 0) {
            const unsigned long long m = std::strtoull(line + 7, nullptr, 16);
            r = sig >= 1 && sig <= 64 && ((m >> (sig - 1)) & 1ull);
            break;
        }
    std::fclose(f);
    return r;
}
#endif

bool ask(Stack& s, long tid, pthread_t* pt) {
    gAnswered = 0;
    gAskTid = tid;
#if defined(__linux__)
    if (syscall(SYS_tgkill, getpid(), tid, stackSignal()) != 0) return false;
#else
    if (!pt || pthread_kill(*pt, stackSignal()) != 0) return false;
#endif
    (void)pt;
    for (int i = 0; i < 200 && !gAnswered.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (!gAnswered.load()) return false;
    s.n = std::min(gPcN, kFrames);
    std::memcpy(s.pc, gPcs, sizeof(void*) * (size_t)s.n);
    return true;
}

std::vector<Stack> capture() {
    installHandler();
    std::vector<Stack> out;
#if defined(__linux__)
    const long self = myTid();
    std::vector<long> tids;
    if (DIR* d = opendir("/proc/self/task")) {
        while (dirent* e = readdir(d))
            if (e->d_name[0] >= '0' && e->d_name[0] <= '9') tids.push_back(std::atol(e->d_name));
        closedir(d);
    }
    std::sort(tids.begin(), tids.end());
    for (long tid : tids) {
        if (tid == self) continue;
        Stack s;
        s.id = (uint64_t)tid;
        s.watched = tid == gWatchedTid.load();
        s.name = threadName(tid);
        s.blocksSignals = blocks(tid, stackSignal());
        if (s.blocksSignals || !ask(s, tid, nullptr)) s.n = 0;
        out.push_back(s);
    }
#else
    // macOS: the watched thread only (others aren't listed without the Mach thread API)
    Stack s;
    s.watched = true;
    s.name = "UI";
    pthread_t p = gWatchedP;
    if (ask(s, 0, &p)) out.push_back(s);
#endif
    gAskTid = 0;
    return out;
}

void writeFrames(FILE* f, const Stack& s) {
    std::fflush(f);
    backtrace_symbols_fd(s.pc, s.n, fileno(f));
}
#endif

std::string writeReport(double stuckSeconds) {
    const std::vector<Stack> stacks = capture();  // first: the threads as they are now
    std::error_code ec;
    std::filesystem::create_directories(gDir, ec);
    const std::string path = (std::filesystem::path(gDir) / ("freeze-" + stamp() + ".txt")).string();
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return {};
    std::fprintf(f, "Welder's window stopped answering for %.1f s (%s). Welder kept running; this is what every thread was doing.\n",
                 stuckSeconds, stamp().c_str());
    std::fprintf(f, "Memory: %.0f MB free of %.0f MB\n", platform::availableRamGB() * 1024, platform::physicalRamGB() * 1024);
    // the watched thread first
    std::vector<const Stack*> order;
    for (auto& s : stacks)
        if (s.watched) order.push_back(&s);
    for (auto& s : stacks)
        if (!s.watched) order.push_back(&s);
    for (const Stack* s : order) {
        std::fprintf(f, "\nThread %llu%s%s%s%s\n", (unsigned long long)s->id, s->name.empty() ? "" : " \"", s->name.c_str(),
                     s->name.empty() ? "" : "\"", s->watched ? "  <- the UI thread" : "");
        if (s->n == 0 && s->blocksSignals) std::fprintf(f, "  (it blocks signals: no stack for it)\n");
        else if (s->n == 0) std::fprintf(f, "  (its stack couldn't be read)\n");
        else writeFrames(f, *s);
    }
    std::fflush(f);
    std::fprintf(f, "%s", crash::recentCrumbs().c_str());
    std::fclose(f);
    std::fprintf(stderr, "Welder's window hasn't answered for %.0f s: what each thread is doing is in %s\n", stuckSeconds, path.c_str());
    crash::crumb("freeze report: " + path);
    return path;
}

void loop() {
    int64_t reportedAt = -1;   // beat value of the stall already reported
    int64_t lastReportMs = -1000000;
    std::string openPath;
    std::unique_lock<std::mutex> l(gM);
    while (!gStop) {
        gCv.wait_for(l, std::chrono::milliseconds(250));
        if (gStop) break;
        const int64_t beat = gBeat.load(), now = nowMs();
        if (beat == 0 || gLimitMs <= 0) continue;
        if (reportedAt >= 0 && beat != reportedAt) {  // it came back
            if (FILE* f = std::fopen(openPath.c_str(), "a")) {
                std::fprintf(f, "\nThe window answered again after %.1f s.\n", (beat - reportedAt) / 1000.0);
                std::fclose(f);
            }
            reportedAt = -1;
        }
        if (gQuiet.load() > 0 || reportedAt >= 0) continue;
        const int64_t stuck = now - beat;
        if (stuck < gLimitMs || now - lastReportMs < 180000) continue;
        const std::string dir = gDir;
        l.unlock();
        std::string path = writeReport(stuck / 1000.0);
        l.lock();
        reportedAt = beat;
        lastReportMs = now;
        openPath = path;
        if (!path.empty()) {
            gLast = path;
            ++gReports;
        }
    }
}

}  // namespace

void start(const std::string& dir, double seconds) {
    if (const char* e = std::getenv("STRATA_WATCHDOG_SECONDS")) seconds = std::atof(e);
    stop();
    std::lock_guard<std::mutex> l(gM);
    gDir = dir;
    gLimitMs = (int64_t)(seconds * 1000);
    if (gLimitMs <= 0) return;
    markWatched();
    gBeat = nowMs();
    gStop = false;
#if !defined(_WIN32)
    installHandler();
#endif
    gThread = std::thread(loop);
}

void stop() {
    {
        std::lock_guard<std::mutex> l(gM);
        gStop = true;
    }
    gCv.notify_all();
    if (gThread.joinable()) gThread.join();
    gBeat = 0;
}

void beat() { gBeat.store(nowMs(), std::memory_order_relaxed); }

Quiet::Quiet() { ++gQuiet; }
Quiet::~Quiet() {
    beat();  // (the time it spent quiet doesn't count)
    --gQuiet;
}

std::string lastReport() {
    std::lock_guard<std::mutex> l(gM);
    return gLast;
}
int reports() { return gReports.load(); }

}  // namespace strata::watchdog
