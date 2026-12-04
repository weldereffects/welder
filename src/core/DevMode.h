// Dev mode: put a fix onto this Welder without waiting for a release.
//
// Every pull request and every push to main is built by GitHub Actions (.github/workflows/build.yml),
// which keeps the Windows zip (and the Linux tarball) as a downloadable "artifact" for 90 days.
// Dev mode finds the build for a PR, for main or for a commit, downloads it with the user's GitHub
// token (GitHub asks for a sign-in to download artifacts, even from a public repository), checks it
// against the SHA-256 GitHub records for it, unpacks it and compares it with this install: only the
// files that differ are swapped in.
//
// Swapping: a running .exe / .dll can't be overwritten on Windows, but it can be renamed. Each file
// being replaced is moved into <install>/.dev/backup (the release's own copy, kept once however many
// dev builds go on top) and the new file put where it was; Welder uses them from its next start.
// Revert moves the release's files back. .dev/revert.bat does the same without Welder (for a dev
// build that won't start; Welder-safe-mode.bat offers it).
//
// Only builds of weldereffects/welder's own branches whose job for this platform passed (it runs the
// self-tests) are installed. The token is kept in the settings folder, encrypted for this Windows
// user (DPAPI); WELDER_GITHUB_TOKEN overrides it.
#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::devmode {

inline constexpr const char* kRepo = "weldereffects/welder";
inline constexpr const char* kWorkflow = ".github/workflows/build.yml";
// Downloading a build needs a token with Actions access, even for a public repository (a classic
// token with no scopes is refused: "You must have the actions scope to download artifacts").
// The page opens GitHub's form for a fine-grained token with Actions: Read-only filled in.
inline constexpr const char* kNewTokenPage =
    "https://github.com/settings/personal-access-tokens/new?name=Welder%20dev%20mode&description=Download%20CI%20builds%20of%20weldereffects%2Fwelder&actions=read";
inline constexpr const char* kTokenNeeds =
    "a fine-grained token with Actions: Read-only on weldereffects/welder, or a classic token with the repo scope";
// Why GitHub refused a download, put plainly: says which token is needed when it was the scope.
std::string downloadRefusal(const std::string& githubMessage, bool authProblem);

// What to install. Text the user types: "157", "#157", "pr 157", a PR's link, "main", a commit
// (7-40 hex digits) or a commit's link.
struct Source {
    enum Kind { None, PR, Main, Commit } kind = None;
    std::string ref;  // the PR's number, "main", or the commit
    std::string label() const;  // "PR #157", "main", "commit 1a2b3c4"
};
Source parseSource(const std::string& text);

// This platform's CI artifact ("windows", "linux"; "" where CI doesn't build one per PR).
std::string artifactName();
// The install this program runs from: the folder above bin/ when bin/ holds welder_ui ("" for a
// build folder or anything else that isn't an unpacked release).
std::string installRoot(const std::string& exeDir);

// ---- GitHub's answers (pure, for tests)
struct Run {
    int64_t id = 0;
    std::string status, conclusion, event, htmlUrl, created;
};
// The newest run of the build workflow among a /actions/runs?head_sha= answer.
bool pickRun(const std::string& json, Run& out, std::string* err);
// This platform's job in a /runs/<id>/jobs answer: "" when it passed, otherwise why not.
std::string jobProblem(const std::string& json, const std::string& jobName);
struct Artifact {
    int64_t id = 0;
    int64_t size = 0;
    std::string digest;  // lowercase hex SHA-256 ("" when GitHub gave none)
    std::string url;     // archive_download_url
};
bool pickArtifact(const std::string& json, const std::string& name, Artifact& out, std::string* err);
// The Location of a 3xx answer's headers (curl -D), "" when none.
std::string redirectLocation(const std::string& headers);

// ---- comparing and swapping
struct Change {
    std::string path;  // relative to the install, with '/'
    bool added = false;  // not in this install yet
};
// The files of newRoot that are missing from root or differ from it. models/ (filled by hand) only
// ever gains files; .dev/ is skipped.
// Files only the AI worker, the docs or helpers read (bin/ml/, docs/, tools/, models/...): swapping
// these needs no restart.
bool liveFile(const std::string& path);
std::vector<Change> diffTrees(const std::string& newRoot, const std::string& root, std::string* err = nullptr);

struct Installed {
    std::string source;       // "PR #157"
    std::string sha;          // the commit built
    std::string title;        // the PR's title or the commit's first line
    std::string runUrl;       // the CI run
    std::string appliedAt;    // "2026-11-30 15:20"
    std::string baseVersion;  // the release underneath
    bool needsRestart = false;     // a program file changed (vs. only the AI worker, docs...)
    bool requirementsChanged = false;  // bin/ml/requirements*.txt: re-run setup-ml
    struct File {
        std::string path;
        bool original = false;  // the release had it (backed up), vs. new with the dev build
    };
    std::vector<File> files;
    bool active() const { return !sha.empty(); }
    std::string label() const;  // "PR #157 @ acf4067"
};
Installed loadInstalled(const std::string& root);

// Moves the changed files from newRoot into root (backing up the release's copies) and records it.
// On a failure part way, what was done is reverted and false returned.
bool apply(const std::string& root, const std::string& newRoot, const std::vector<Change>& changes, Installed info,
           std::string* err);
// Puts the release's files back and forgets the dev build.
bool revert(const std::string& root, std::string* err);
// Removes what earlier swaps left (files that were in use then). Call at start.
void cleanup(const std::string& root);
// The text of .dev/revert.bat for a record.
std::string revertScript(const Installed& in);

// ---- the token
std::string loadToken();  // WELDER_GITHUB_TOKEN, else the saved one, else ""
bool tokenFromEnv();
bool saveToken(const std::string& token, std::string* err);  // "" removes it

// ---- the download, on a thread
class Fetcher {
public:
    enum class State { Idle, Busy, Ready, Failed };
    ~Fetcher();
    // Finds, downloads, checks and compares the build of `src` (does nothing while busy).
    // root: the install; work goes to <root>/.dev/work.
    void start(const Source& src, const std::string& root, const std::string& version);
    void cancel();
    State state();
    std::string step();   // what it's doing now
    double progress();    // 0..1 while downloading, -1 otherwise
    std::string error();
    // Once Ready: the build unpacked, what differs, and its record for apply().
    std::string newRoot();
    std::vector<Change> changes();
    Installed info();
    void reset();  // Ready / Failed -> Idle

    // Tests: answers from these files instead of GitHub (each GitHub path's '/', '?', '=', '&'
    // made '_'), and the artifact from <dir>/artifact.zip.
    static void setOfflineDir(const std::string& dir);

private:
    void run(Source src, std::string root, std::string version);
    void setStep(const std::string& s);
    std::mutex m_;
    State state_ = State::Idle;
    std::string step_, error_, newRoot_;
    std::vector<Change> changes_;
    Installed info_;
    double progress_ = -1;
    bool cancel_ = false;
    std::thread thread_;
};

}  // namespace strata::devmode
