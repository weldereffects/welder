// Freeze reports: when the editor's UI thread stops answering, write down what every thread was doing.
//
// Crash reports (Crash.h) only cover a process that dies. A freeze ("it hung, I had to kill it")
// left nothing to go on. The UI thread beats once a frame; when no beat comes for a few seconds,
// the watchdog thread writes <crash dir>/freeze-<time>.txt: how long it has been stuck, the stack of
// every thread (module+offset and a name where there is one) and the breadcrumbs. It doesn't stop
// the app - many freezes end by themselves - and when the beats come back it notes how long it was.
// One report per freeze, at most one every few minutes.
#pragma once

#include <string>

namespace strata::watchdog {

// Watch the calling thread (the UI thread), reporting stalls longer than `seconds` into `dir`.
// STRATA_WATCHDOG_SECONDS overrides the time (0 turns the watchdog off). Calling it again changes the
// settings (tests).
void start(const std::string& dir, double seconds);
void stop();

// The watched thread is alive (once a frame; cheap).
void beat();

// While one of these lives, the watched thread is busy on purpose (a native file dialog, a modal
// wait the user asked for): no report.
class Quiet {
public:
    Quiet();
    ~Quiet();
    Quiet(const Quiet&) = delete;
    Quiet& operator=(const Quiet&) = delete;
};

// The last freeze report written in this run ("" if none), and how many were written.
std::string lastReport();
int reports();

}  // namespace strata::watchdog
