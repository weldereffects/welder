// Editor state shared by all panels: the comp, the background renderer,
// selection, undo, and file operations.
//
// Threading: the UI thread owns the comp. The viewer render thread and the
// batch renderer only read it, under a shared lock. Edits are queued and
// applied by the UI thread when it can take the exclusive lock without
// waiting; the UI thread never blocks on a render.
//
// Viewer renders are progressive: when the last render of the viewed node was
// slow, a quick low-resolution pass is shown first and then refined. While a
// knob is being dragged only the quick passes run, so the viewer keeps up.
#pragma once

#include "core/HalfImage.h"
#include "core/Memory.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "core/Comp.h"
#include "core/DiskCache.h"
#include "core/Engine.h"
#include "core/Update.h"
#include "core/DevMode.h"

namespace strata::ui {

// Writes a file via a temporary next to it, so a crash mid-write never leaves it half written.
bool writeFileAtomic(const std::string& path, const std::string& text, std::string* err, bool backup = false);

struct ViewResult {
    ImagePtr image;   // null if nothing to show; bounds are pixels at `scale`
    ImagePtr imageB;  // the A/B compare node's image (same region / scale), when comparing
    // From the playback cache: the same pixels as `image`, as stored (half floats). The viewer
    // uploads these directly instead of copying the float image (#96).
    std::shared_ptr<const HalfImage> half, halfB;
    std::string nodeB;
    double scale = 1; // render scale of `image`
    Format format;    // full-resolution format
    Box bbox;         // full-resolution bbox
    std::string node;
    double frame = 0;
    std::string error;
    double ms = 0;
    bool fromDisk = false;  // read back from the disk cache
    uint64_t serial = 0;    // increments with each finished render
    uint64_t edits = 0;     // it has every edit up to this one (App::editGeneration)
    uint64_t content = 0;   // what it shows (the node and all upstream, B, the project): see App::viewStamp
    std::string layer;      // the layer it was rendered to show ("": all of them)
    bool lean = false;      // only that layer (and the main picture) is in it: the others weren't needed (Engine::focus)
    bool shows(const std::string& l) const { return !lean || l == layer; }
    bool whole = false;     // all of the image is in `image` (the region asked for didn't crop it)
    // Playback (#210): a cached frame's pixels aren't converted to floats on every tick, since the
    // viewer uploads `half` directly. Set while `image` holds the right bounds and channels but not
    // yet these pixels; pixels() fills it on first use (shared by every copy of this result).
    std::shared_ptr<std::atomic<bool>> pixelsStale;
    std::shared_ptr<std::atomic<bool>> pixelsStaleB;  // the same for `imageB` (pixelsB)
};

// The result's float pixels, converted from the half-float frame first if playback skipped that.
inline const Image& pixels(const ViewResult& r) {
    if (r.pixelsStale && r.pixelsStale->exchange(false) && r.half && r.image)
        r.half->unpackInto(const_cast<Image&>(*r.image));
    return *r.image;
}

inline const Image& pixelsB(const ViewResult& r) {
    if (r.pixelsStaleB && r.pixelsStaleB->exchange(false) && r.halfB && r.imageB)
        r.halfB->unpackInto(const_cast<Image&>(*r.imageB));
    return *r.imageB;
}

// One value of the result at (x, y) in its own (render-scale) pixels: from the half-float frame
// when the floats haven't been filled in, so a pixel readout doesn't convert the whole frame.
inline float pixelAt(const ViewResult& r, int x, int y, int c) {
    if (r.pixelsStale && r.pixelsStale->load() && r.half && r.image) {
        const HalfImage& h = *r.half;
        const int n = (int)h.channels.size();
        if (c < 0 || c >= n || !h.bounds.contains(x, y)) return 0.0f;
        const size_t i = ((size_t)(y - h.bounds.y1) * h.bounds.width() + (x - h.bounds.x1)) * n + c;
        return i < h.data.size() ? halfbits::toFloat(h.data[i]) : 0.0f;
    }
    return r.image ? r.image->at(x, y, c) : 0.0f;
}

struct TrackStatus {
    bool running = false;
    std::string node;
    double frame = 0;
    int done = 0, total = 0;
    std::string label;  // what's running ("tracking features", "solving ...")
    double started = 0;  // when it started (seconds, ImGui-independent steady clock)
};

// What a Tracker's tracking job is looking at right now (drawn in the viewer while it runs):
// the search area of the frame being tracked, where the feature was found and how well.
struct TrackLive {
    int track = -1;
    double frame = 0;
    double fx = 0, fy = 0;            // the feature (pattern centre)
    double a = 1, b = 0, c = 0, d = 1;  // its warp
    double error = 0;
    Box box;                          // the search area (image pixels)
    std::shared_ptr<const std::vector<unsigned char>> rgba;  // that area, display-encoded, top row first
    uint64_t serial = 0;
};

// A region of a Tracker's input on some frame (full resolution), for the zoom window and the
// keyframe snapshots.
struct TrackPatch {
    std::shared_ptr<const std::vector<unsigned char>> rgba;  // display-encoded RGBA8, top row first
    Box box;
    double frame = 0;
    uint64_t serial = 0;
};

// Writing an ML node's inputs out as a job (before the worker runs it).
struct MLExportStatus {
    bool running = false;
    std::string node, slot;
    int done = 0, total = 0;
    std::string label;
    bool failed = false;  // the job couldn't be written: label says why (shown by the node's button)
};

// Render > Render... (the classic Render dialog): which frames and Writes, and how.
struct RenderRequest {
    std::vector<double> frames;          // sorted
    std::vector<std::string> writes;     // empty: every enabled Write
    bool proxy = false;                  // at the project's proxy scale
    bool frameServer = false;            // several background processes, frames split between them
    bool continueOnError = true;         // a failed frame is logged and the render goes on
};

struct BatchStatus {
    bool running = false;
    double first = 0, last = 0, current = 0;
    int done = 0, total = 0;
    int failed = 0;
    std::vector<std::string> errors;     // "frame 1052 Write1: ..." (the first few)
    int workers = 0;                     // frame server processes (0: rendered in the editor)
    double started = 0, finished = 0;    // seconds (steady clock)
    std::string currentNode, error, lastFile;
    std::vector<std::string> report;     // when finished: time per frame, threads, the slowest nodes
};

class App {
public:
    App();
    ~App();

    // ------------------------------------------------------------ comp
    std::unique_ptr<Comp> comp;
    std::string compPath;  // empty for an unsaved comp
    bool dirty = false;
    std::shared_timed_mutex compM;

    // ------------------------------------------------------------ editor state
    double frame = 1;
    std::atomic<bool> playing{false};
    int playDir = 1;                        // +1 forward (L), -1 backward (J)
    std::string viewed;                     // node shown in the active viewer (its Viewer node's A pipe)
    std::set<std::string> selection;
    std::deque<std::string> panels;         // properties bin, most recent first
    std::set<std::string> panelsToExpand;   // just opened: shown expanded (even if collapsed before), the bin brought forward
    std::set<std::string> panelsCollapsed;  // panels folded in the bin: their viewer overlays and tools are off (#29)
    std::set<std::string> panelsFloating;   // panels floating in windows of their own (open, like the bin's)
    bool floatNewPanels = false;            // the bin's lock (#105): panels opened from now on float instead
    std::vector<std::string> panelsToFloat; // opened while locked: the properties panel floats them next frame
    // Panels closed from their tab's right-click menu (#105), kept between runs; Window brings them back.
    // With the Properties panel closed, every node opens in a floating window.
    std::vector<std::string> closedPanels;
    bool panelClosed(const std::string& panel) const {
        return std::find(closedPanels.begin(), closedPanels.end(), panel) != closedPanels.end();
    }
    void setPanelClosed(const std::string& panel, bool closed);
    std::string panelFocus;                 // the panel last opened or clicked in: its node's viewer tools win
    int maxPanels = 6;
    std::string status;                     // one-line status message
    std::deque<std::string> log;            // messages panel

    // ------------------------------------------------------------ editing
    // Queue a change to the comp. Applied before the next render.
    void edit(std::function<void(Comp&)> fn);
    // Bumps each time queued edits are applied (with the comp's address, a cheap "has the script changed").
    uint64_t compRevision() const { return compRevision_; }
    uint64_t compLoads = 0;   // bumps when a comp is opened or a new one started (Python callbacks)
    uint64_t compSaves = 0;   // bumps on each save
    // Record the current state for undo (call at the start of a gesture).
    void checkpoint(bool viewerPipes = false);  // viewerPipes: undoing it re-routes the viewers too (#46)
    // The same in two halves, for changes that come in over time (a Python script): the state
    // before, then once it is over, one undo step back to it.
    std::string undoState() const { return snapshot(); }
    void pushUndoState(const std::string& before);
    // Renders reading the comp give way at the next applyEdits (an edit made outside the edit queue,
    // a script's, waits for the lock), without marking the comp modified.
    void yieldComp() { viewEdit([](Comp&) {}); }
    void undo();
    void redo();
    bool canUndo() const { return !undo_.empty(); }
    bool canRedo() const { return !redo_.empty(); }
    // Apply queued edits if the renderers allow it. Called once per UI frame.
    void applyEdits();
    bool editsPending() const { return !pending_.empty(); }

    // ------------------------------------------------------------ viewers (Viewer nodes)
    // Each viewer panel looks through a Viewer node: ten numbered pipes (keys 1-9, 0), the A pipe
    // shown, a B pipe to compare against. The active one drives `viewed` and the playback cache.
    std::string activeViewer;
    static int pipeIndex(int pipe) { return ((pipe % 10) + 9) % 10; }  // key 1..9, 0 -> input 0..9
    Node* viewerNode(const std::string& name = "") const;  // a Viewer node ("" = the active one), or null
    std::vector<Node*> viewerNodes() const;                // all top-level ones, in comp order
    // Connect pipe `pipe` of the active viewer (made if there is none) to `node` ("" = keep what's
    // there) and make it the A (or B) buffer.
    void viewPipe(int pipe, const std::string& node, bool asB = false);
    // Change a Viewer node's param without marking the script modified or adding an undo step.
    void setViewerParam(const std::string& viewer, const std::string& key, const json& v);
    std::string newViewer();  // Ctrl+I: another Viewer node, made active; returns its name
    void syncViewer();        // viewed / compare from the active Viewer node (called every UI frame)
    // Viewers that aren't the active one render on their own thread (no playback cache): ask for
    // a view and read the latest result.
    void requestAuxView(const std::string& viewer, const std::string& node, const std::string& compare, double f,
                        const Box& region, double scale, const std::string& layer = "");
    ViewResult auxResult(const std::string& viewer);

    // ------------------------------------------------------------ viewer rendering
    void requestView(bool force = false);  // render `viewed` at `frame` (coalesced); ignored while paused unless forced
    std::atomic<bool> viewPaused{false};   // P over the viewer: stop updating; U: update once
    ViewResult result();  // latest finished render
    bool rendering() const { return busy_; }
    // What the viewer shows: a region in full-resolution pixels (empty = the
    // whole format) and the render scale it needs. Re-renders when it changes.
    // exact: the viewer shows a region of interest (ROI): the read-ahead replaces cached frames that hold
    // much more than it (the whole image, from before ROI went on) with ROI-sized ones (#126)
    void setViewWindow(const Box& region, double scale, bool exact = false);
    // The layer the viewer shows ("rgba", "diffuse"): with many in the pipe, only it is rendered.
    void setViewLayer(const std::string& layer);
    std::string viewLayer();
    // Called from the render thread when a new result is ready (wake the UI).
    std::function<void()> onResult;
    // Time of the last finished full-quality pass, for the status line.
    double lastRenderMs() const { return lastMs_; }
    double viewScale() {
        std::lock_guard<std::mutex> l(reqM_);
        return viewScale_;
    }
    // A mouse gesture (a handle or knob drag, a pan) is under way: the viewer renders at the scale
    // that keeps up (from what a full pass cost last time), with no refining pass to be thrown away
    // at the next step. Letting go renders full quality. Set once per UI frame.
    void setGesture(bool on);
    bool gesture() const { return gesture_; }
    // The scale a pass during a gesture renders at: the finest power-of-two step of `target` whose
    // cost, scaled from `targetMs` by pixel count, fits `budgetMs` (1/16 at the coarsest).
    static double gestureScale(double target, double targetMs, double budgetMs = 40);
    // The Performance panel: while on, the viewer's renders are timed per node.
    struct PerfSnapshot {
        std::string node;                    // what was rendered
        double frame = 0, scale = 1, ms = 0;  // its frame, render scale and time
        std::vector<Engine::NodeTime> nodes;  // each node's own time in it, slowest first
        int peakThreads = 0, threads = 0;
        CacheStats cache;
        uint64_t serial = 0;  // bumps with each new snapshot
    };
    void setProfiling(bool on);
    bool profiling() const { return profiling_; }
    PerfSnapshot perfSnapshot();
    // A/B compare: also render this node (same frame / region / scale) into ViewResult::imageB.
    void setCompareNode(const std::string& name);
    std::string compareNode();

    // ------------------------------------------------------------ RAM playback cache
    // Finished viewer frames are kept (up to cacheBudgetMB) for real-time
    // playback; any edit, or a different zoom / pan, makes them stale.
    size_t cacheBudgetMB = 3072;
    // File > Open Recent: the last scripts opened or saved, most recent first (kept in the settings).
    std::vector<std::string> recentFiles;
    static constexpr size_t kMaxRecent = 10;
    void addRecent(const std::string& path);
    void clearRecent();
    std::string themeName = "graphite";  // the setting: Preferences > Appearance (ui/Theme.cpp)
    bool themeChosen = false;            // picked in Preferences (only then is it saved, so the default can change)
    float uiScaleSetting = 0;            // the setting: Preferences > Appearance > UI scale (0 = automatic); applied at start
    bool uncPaths = true;         // the setting: mapped drive paths (S:\\...) become \\\\server\\share\\... (core/NetPath.h)
    bool askMatchProject = true;  // the setting: offer to match the project to a new script's first Read
    bool rightAnglePipes = false; // the setting: node graph pipes drawn with square corners
    bool altDragCuts = true;      // the setting: Alt+drag in the node graph cuts pipes (off: it pans)
    bool graphLeftToRight = false;  // Preferences > Node Graph: the graph runs left to right (off: top to bottom)
    bool sidePorts = true;        // the setting: A and mask inputs on the side facing their source (B stays on top)
    bool dropSequences = true;    // the setting: a dropped image frame brings its whole sequence, a dropped folder its sequences (#185)
    bool newNodeOnA = false;      // the setting: a new Merge-type node takes the selected node on its A input (#174), else B
    // the settings: what the node search lists first when a wire is dropped in empty space (#245)
    bool wireSuggestFit = true, wireSuggestRecent = true, wireSuggestUsed = true;
    std::vector<std::string> recentNodes;   // node types made by hand, the last one first (kept in the settings)
    std::map<std::string, int> nodeUses;    // ... and how often each was
    void countNode(const std::string& type);
    float graphSnapPx = 16;       // the setting: how near (screen px) a dragged node snaps into line with its pipes
    bool curvedPipes = false;     // the setting: node graph pipes drawn as smooth curves (wins over right-angle pipes)
    bool pipeChannels = false;    // the setting: each pipe names the channels flowing down it (rgba, rgb+depth...)
    int rotoShowPoints = 0;       // the setting: roto points shown on the selected / current / hovered shapes (0) or on all (1)
    // The viewer is drawing the last edits itself (paint strokes waiting for their render): no quick
    // low-res pass first, which would only put a blocky picture under them for a moment (#235).
    std::atomic<bool> editsPreviewed{false};
    bool autoProxy = true;        // the setting: quick low-res previews of slow renders while you work (viewer toolbar, #126)
    std::string up3d = "y";      // 3D viewer up axis: "y" or "z" (the viewer's own views; the scene is unchanged)
    std::string nav3d = "maya";  // 3D viewer mouse: "maya" (Alt + buttons; middle pans) or "blender" (middle orbits, Shift pans, Ctrl zooms)
    bool middleDragZooms = false; // the setting: a middle-button drag zooms (tablets without a wheel); Alt+middle-drag always does
    bool matchArmed = false;      // this script has had no media yet (the first Read's file brings the offer)
    double playbackCacheGB = 0;  // the setting; 0 = automatic (a quarter of the RAM, 3..64 GB)
    void setPlaybackCacheGB(double gb);
    bool cacheFrame(double frame) const;    // a fresh cached frame exists for what the viewer shows
    std::vector<int> cachedFrames();        // for the timeline
    // Frames of what the viewer shows that the disk cache holds (first..last; refreshed twice a second).
    std::vector<int> diskCachedFrames(int first, int last);
    void setPrecache(bool on);              // render the play range into the cache in the background
    bool precaching() const { return precache_; }
    void clearFrameCache();

    // ------------------------------------------------------------ disk cache
    // Finished frames that took a while (diskCacheMinMs) are also written to
    // disk, keyed by content: they come back after an undo, once the RAM caches
    // have let them go, and in later sessions. Stored as half floats.
    DiskCache* diskCache() { return disk_.get(); }
    double diskCacheMinMs = 120;
    void setDiskCacheGB(double gb);  // 0 turns it off
    double diskCacheGB = 20;         // the setting (STRATA_DISK_CACHE_GB overrides it)
    std::string pythonInterpreter;   // Preferences > Python: the Python scripts run with ("" = found automatically)
    bool runInitScript = true;       // run <config>/init.py when the editor starts
    bool mcpEnabled = false;         // Preferences > MCP server: AI clients can drive the editor (McpService.h)
    int mcpPort = 9471;              // its port on 127.0.0.1
    bool mcpAllowRemote = false;     // listen on every network interface, not only 127.0.0.1

    // ------------------------------------------------------------ settings
    std::string settingsPath;  // settings.json in the config folder
    // The cache folder (Preferences; "" = the default): the disk cache, Blender, ML jobs, temporary files.
    std::string cacheDirSetting;
    std::string mlHomeSetting;               // Preferences > ML models: the ML folder ("" = the default; WELDER_ML_HOME wins)
    bool setMlHome(const std::string& dir);  // false: it can't be used (said in a message)
    void setHideAI(bool hide);               // Preferences > Node Graph > Hide AI tools (Schema aiHidden())
    void setCacheDir(const std::string& dir);
    void loadSettings();
    void saveSettings();
    // ---- is there a newer Welder? (#85; Shell.cpp asks GitHub at most every 12 hours, Help > Check for Updates any time)
    bool checkUpdates = true;     // Preferences > Updates
    double updateLastCheck = 0;   // when the last check finished (seconds since 1970)
    std::string updateSkip;       // "Skip this version": no banner until a newer one than this
    update::Release updateFound;  // the newest newer release the last check found (version "": none)
    update::Checker updateChecker;
    // ---- dev mode: a PR's / main's CI build swapped into this install (core/DevMode.h; Preferences > Dev mode)
    std::string devRoot;   // this install ("" when not running from an unpacked release)
    std::string devLabel;  // the dev build installed ("PR #157 @ acf4067"; "": the release as shipped)
    devmode::Fetcher devFetcher;
    bool restartAfterQuit = false;  // start Welder again once it has closed (to use new files)

    // ------------------------------------------------------------ batch rendering
    // Render Write nodes for a frame range: all enabled ones, or only `names`.
    void renderWrites(double first, double last, std::vector<std::string> names = {});
    void renderWrites(const RenderRequest& r);
    // Drop every cached tile (the classic "clear buffers", F12).
    void clearCaches();
    void cancelBatch() { batchCancel_ = true; }
    BatchStatus batchStatus();
    void resetBatchStatus();

    // ------------------------------------------------------------ files
    bool newComp();
    bool open(const std::string& path, std::string* err);
    // Nodes the last .nk import couldn't translate exactly (node -> what the importer said), shown
    // in the graph with a coloured outline (issue #11). Cleared when another script is opened.
    std::map<std::string, std::string> importWarnings;
    // A .nk import that failed: shown in a dialog (the status line alone was easy to miss, #27). Cleared by the dialog.
    std::string importError;
    bool save(const std::string& path, std::string* err);  // atomic: a crash mid-save leaves the old script

    // ---- autosave: every autosaveSecs (0: off) while there are unsaved changes, a copy of the comp
    // goes to <config>/autosave (written on a background thread). Saving the comp, or throwing its
    // changes away, removes it. Opening a script with a newer autosave (or starting with an untitled
    // one left over) sets `recovery`, and the UI offers it.
    double autosaveSecs = 30;
    void tickAutosave(bool userBusy);  // each UI frame; userBusy: a drag is under way (wait for it)
    void discardAutosave();            // the current comp's (its changes were thrown away)
    struct Recovery {
        std::string autosave;  // the autosave file
        std::string original;  // the script it belongs to (empty: an untitled comp)
        double minutesOld = 0;
    };
    Recovery recovery;
    void checkAutosave();                    // sets `recovery` for the current comp, if there is one
    bool recoverAutosave(std::string* err);  // opens `recovery` (unsaved, under the original's name)
    std::string autosavePath(const std::string& compPath) const;
    bool importNk(const std::string& nkPath, std::string* err);
    // Nodes copied in another .nk app (its clipboard text) -> {"strata_nodes"} entries; null on failure.
    json nkToNodes(const std::string& nkText, std::string* err);
    // Bumped by every applied edit (for UI caches of what the comp holds).
    uint64_t editGeneration() const { return editGen_.load(); }
    // Folders searched for gizmos (.gizmo, and Welder's .sgizmo): Welder's own,
    // WELDER_GIZMO_PATH (or STRATA_GIZMO_PATH).
    std::vector<std::string> gizmoDirs() const;
    std::string userGizmoDir() const;  // where "Save as gizmo" writes
    std::string toolsDir() const;  // where nk2strata.py lives

    // ------------------------------------------------------------ helpers
    Node* node(const std::string& name) const { return comp ? comp->find(name) : nullptr; }
    void message(const std::string& m);
    void openPanel(const std::string& name);
    void closePanel(const std::string& name);
    // Its panel is showing: open in the bin and not folded, or floating. Only these nodes' viewer
    // tools and handles are shown.
    bool panelShown(const std::string& name) const;
    void setViewed(const std::string& name);
    // Channels a node outputs at the current frame, worked out off the UI thread
    // (a Read may have to open its file). Returns the last known list, empty
    // until the first answer; `ready` is false while an update is pending.
    ChannelSet channelsOf(const std::string& node, bool* ready = nullptr);
    // What the properties panels show about a node at the current frame: its
    // channels, format, bbox and Node::info (file metadata...), from a
    // background engine. Empty until it arrives.
    struct NodeInfo {
        ChannelSet channels;
        Format format;
        Box bbox;
        json info;
        json metadata;  // Node::metadata at the frame (#99)
        std::string error;
        bool valid = false;
    };
    NodeInfo nodeInfo(const std::string& node, bool* ready = nullptr);
    // ------------------------------------------------------------ tracking
    // Track the given tracks of a Tracker node from the current frame, one frame
    // (all = false) or to the end of the visible range, forwards (dir 1),
    // backwards (-1) or both ways (0: forwards, then backwards from the same frame). Runs in the background; results arrive through pollTracking().
    void startTracking(const std::string& node, std::vector<int> tracks, int dir, bool all);
    // Track over a range of frames (the R button): from `from` towards `to`.
    void startTrackingRange(const std::string& node, std::vector<int> tracks, double from, double to);
    // Keyframe tracking: between the keyframes either side of the current frame (all = false),
    // or between every pair of keyframes (all = true), for the given tracks (empty: all enabled).
    void startKeyTracking(const std::string& node, std::vector<int> tracks, bool all);
    // Between given keyframe pairs (retracking after a keyframe was moved or made): (track, from, to).
    void startKeySegments(const std::string& node, std::vector<std::tuple<int, double, double>> segments);
    std::vector<TrackLive> trackLive();
    // A region of a Tracker's input on `frame`, rendered in the background: the one for that
    // frame and region when ready (null until then).
    std::shared_ptr<const TrackPatch> trackerPatch(const std::string& tracker, double frame, const Box& box);
    // Planar-track a PlanarTracker node from the current frame (same controls).
    void startPlanarTracking(const std::string& node, int dir, bool all);
    void startPlanarTrackingRange(const std::string& node, double from, double to);
    // CameraTracker: track features through its range / solve the camera.
    void startCameraTracking(const std::string& node);
    // WarpStabilize: measure the camera motion through the input's range (Analyse).
    void startStabilizing(const std::string& node);
    // CurveTool: run its analysis over the input's range (Go!).
    void startCurveTool(const std::string& node);
    void startCameraSolve(const std::string& node);
    void stopTracking() { trackCancel_ = true; }
    TrackStatus trackStatus();
    // UI thread, once per frame: store finished tracking results as keys.
    void pollTracking();

    // ------------------------------------------------------------ ML nodes (worker jobs)
    // Write the inputs of an ML node's job (slot "main", or "render" for NeRF)
    // and queue it for the worker. A finished job with the same key is reused.
    void startMLJob(const std::string& node, const std::string& slot);
    void cancelMLJob(const std::string& node, const std::string& slot);
    MLExportStatus mlExportStatus();
    // UI thread, once per frame: attach finished jobs to their nodes.
    void pollML();

    // ------------------------------------------------------------ 3D viewer
    struct Texture3D {
        ImagePtr image;      // RGBA covering the node's format (at a reduced scale)
        int w = 0, h = 0;    // that format at the scale
        ChannelSet channels;  // a postage stamp: all the node has (the image may hold fewer)
        uint64_t hash = 0;   // of the node when it was rendered
        uint64_t serial = 0;
    };
    // The image of `node` at `frame` for the 3D viewer (at most ~1024 px across),
    // rendered in the background. Returns the latest one (possibly of an older
    // state of the comp); null until the first is ready.
    std::shared_ptr<const Texture3D> texture3D(const std::string& node, double frame);
    // A node's postage stamp (Read nodes in the graph): the same, about 200 px across,
    // for the current frame; not re-rendered during playback.
    // Textures or postage stamps still being made (screenshots wait for them).
    bool texturesPending();
    std::shared_ptr<const Texture3D> thumbnail(const std::string& node);
    // An engine for UI-thread queries (hashes, formats, 3D scene evaluation).
    Engine& uiEngine();

    // Average RGBA of `box` (full-resolution pixels) of a node, or of its input
    // `input` (>= 0), rendered now at full resolution. False if nothing to sample.
    bool samplePixels(const std::string& node, int input, const Box& box, double frame, float rgba[4]);
    // Every channel of `box` from a node (or its input), full resolution; null on failure.
    ImagePtr pickImage(const std::string& node, int input, const Box& box, double frame);
    // The deep samples of a node at full-resolution pixel (x, y), rendered now (the viewer's
    // readout); null when the node gives no deep samples of its own, or on failure.
    DeepPtr deepSamplesAt(const std::string& node, int x, int y, double frame);
    // Range the timeline shows (its Global / Input / Custom menu): the project
    // range, the viewed node's input range, or the custom range.
    std::pair<double, double> visibleRange() const;
    // Frame range used for playback: the in/out points when set, else the visible range.
    std::pair<double, double> playRange() const;
    // The properties-bin entry for the project settings (not a node).
    static constexpr const char* kProjectPanel = "\x01Project Settings";
    void renameRefs(const std::string& from, const std::string& to);  // keep selection/panels in sync
    std::string exeDir;

private:
    void workerLoop();
    void batchLoop(RenderRequest r);
    void frameServerLoop(const RenderRequest& r, const std::vector<Node*>& writes);
    void resetEngine();
    std::string snapshot() const;
    void restore(const std::string& snap);

    std::unique_ptr<Engine> engine_;
    double lastAutosave_ = 0;
    std::thread autosaveThread_;
    std::atomic<bool> autosaveBusy_{false};
    void adoptComp(std::shared_ptr<Comp> loaded);  // (open and recover)
    std::atomic<bool> profiling_{false};
    std::mutex perfM_;
    PerfSnapshot perf_;
    std::unique_ptr<DiskCache> disk_;
    std::vector<std::vector<std::string>> pythonCandidates() const;
    bool runImporter(const std::vector<std::string>& args, std::string* err);
    std::vector<std::string> gizmoArgs() const;
    // A frame from the disk cache, or rendered (and then stored if it was slow).
    ImagePtr renderCached(Engine& e, Node* n, double f, const Box& show, bool* fromDisk);
    static Box viewBox(const Format& fmt, const Box& dod, double sc, const Box& region);
    bool diskHasView(const std::string& node, double f, double sc, const Box& region, const std::string& layer);
    bool cleanAfterApply_ = false;  // set by open/new so loading doesn't mark the comp modified
    uint64_t compRevision_ = 0;
    bool dirtyAfterApply_ = false;  // set by recoverAutosave: the loaded comp is unsaved
    // the timeline's disk-cache line: scanned on a thread of its own (it reads every frame's
    // hash, which for a Read means its files), never on the UI thread
    struct DiskScan {
        std::string key, node;
        std::string layer;
        double scale = 1;
        Box region;
        int first = 0, last = -1;
    };
    DiskScan diskWant_;
    std::vector<int> diskMemo_;
    std::string diskMemoKey_;
    double diskMemoT_ = -1;
    std::mutex diskM_;
    std::condition_variable diskCv_;
    bool diskQuit_ = false;
    std::thread diskScan_;
    std::unique_ptr<Engine> diskEngine_;
    void diskScanLoop();
    size_t viewEdits_ = 0;          // pending edits that only change what's viewed (don't mark modified)
    void viewEdit(std::function<void(Comp&)> fn);
    void ensureViewer(Comp& c, const std::string& view);  // a Viewer node, connected to `view` (inside an edit)
    // the secondary viewers' renderer
    struct AuxReq {
        std::string node, compare;
        double frame = 1, scale = 1;
        Box region;
        std::string layer;
        uint64_t gen = 0;  // editGen_ when asked
        bool operator==(const AuxReq& o) const {
            return node == o.node && compare == o.compare && frame == o.frame && scale == o.scale && region == o.region && layer == o.layer && gen == o.gen;
        }
    };
    std::map<std::string, AuxReq> auxWant_, auxDone_;  // by viewer, guarded by auxM_
    std::map<std::string, ViewResult> auxRes_;
    std::mutex auxM_;
    std::condition_variable auxCv_;
    bool auxQuit_ = false;
    std::thread aux_;
    std::unique_ptr<Engine> auxEngine_;
    void auxLoop();
    std::vector<std::function<void(Comp&)>> pending_;
    std::vector<std::string> undo_, redo_;

    struct CachedFrame {
        ViewResult r;  // without its images: they're kept below in half floats (twice the frames in the same RAM)
        std::shared_ptr<const HalfImage> image, imageB;
        uint64_t gen = 0;
        double scale = 0;
        Box region;
        std::string compare;
        size_t bytes = 0;
        uint64_t content = 0;  // ViewResult::content: an edit that leaves it the same keeps the frame
        uint64_t checked = 0;  // editGen_ its content was last checked at (revalStep)
    };
    bool servesView(const CachedFrame& c, double scale, const Box& region, const std::string& compare, const std::string& layer) const;  // resM_ held
    std::map<std::pair<std::string, int>, CachedFrame> frameCache_;  // (node, frame), guarded by resM_
    std::vector<std::shared_ptr<Image>> unpackPool_;  // images cached frames were unpacked into, reused once nothing holds them (resM_)
    ImagePtr unpackFrame(const HalfImage& h, bool fill = true);  // with resM_ held
    std::deque<std::pair<std::string, int>> frameLru_;
    size_t frameBytes_ = 0;
    std::atomic<uint64_t> editGen_{0};
    std::atomic<bool> precache_{false};
    std::atomic<uint64_t> resultSerial_{0};
    std::string compareNode_;  // guarded by reqM_
    void storeFrame(const ViewResult& r, uint64_t gen, double scale, const Box& region, const std::string& compare);
    // forGen: the render thread's request; nothing is taken once a newer request came in, which
    // would otherwise be marked done unseen (playback stuck on a frame)
    bool takeCached(const std::string& node, double frame, uint64_t forGen = 0);
    // render `node` at `f` for the viewer (A, and B when comparing); throws RenderCancelled
    ViewResult renderView(Engine& e, const std::string& node, const std::string& compare, double f, double sc, const Box& region,
                          const std::string& layer);

    // Playback read-ahead: while playing (or precaching), these render the frames after the
    // playhead into the RAM cache in parallel, each with its own engine. They stand aside
    // (cancelled) whenever an edit waits for the comp.
    std::vector<std::thread> ahead_;
    std::vector<std::unique_ptr<Engine>> aheadEngines_;
    std::set<std::pair<std::string, int>> inflight_;  // frames being rendered ahead, guarded by resM_
    std::condition_variable aheadCv_;                  // with reqM_
    int playDirSnap_ = 1;                              // playDir as of the last request, guarded by reqM_
    void aheadLoop(int idx);
    bool aheadFresh(const std::string& node, int f, double scale, const Box& region, const std::string& compare, const std::string& layer);

    std::thread worker_;
    std::mutex reqM_;
    std::condition_variable reqCv_;
    bool quit_ = false;
    uint64_t reqGen_ = 0, doneGen_ = 0;
    std::string reqNode_;
    double reqFrame_ = 1;
    std::string viewLayer_ = "rgba";
    Box viewRegion_;            // full-res pixels; empty = whole format
    double viewScale_ = 1.0;
    std::atomic<bool> busy_{false};
    std::atomic<bool> viewExact_{false};  // setViewWindow's `exact`
    std::atomic<bool> mainPlayRender_{false};  // the worker renders the frame playback waits for itself (#46)
    std::atomic<bool> slowFrames_{false};      // the viewed node's frames take over a second at the view's scale
    std::atomic<bool> playPrimed_{false};      // since Play, the worker has shown a frame (the read-ahead waits till then)
    std::atomic<bool> passIsRefine_{false};
    std::atomic<bool> passIsPreview_{false};
    std::atomic<bool> gesture_{false};
    std::atomic<double> shownScale_{0};  // the scale of the last image handed to the viewer
    std::atomic<bool> editsWaiting_{false};
    // A render thread's read lock on the comp. While edits are waiting it first gives way (up to a
    // quarter second), so a stream of renders (playback's read-ahead) can't keep an edit out:
    // nodes added or changed during playback show up at once. (The UI thread never waits here.)
    // A read lock on the comp for a render thread; WELDER_DEBUG_EDITS reports holds that kept an edit waiting.
    struct CompRead {
        std::shared_lock<std::shared_timed_mutex> l;
        const char* who = "?";
        int64_t t0 = 0;
        const std::atomic<bool>* waiting = nullptr;
        CompRead() = default;
        CompRead(CompRead&&) = default;
        ~CompRead();
    };
    CompRead readComp(const char* who = "?");
    // The content of a viewer image (under the comp lock): the node's hash (its knobs and everything
    // upstream, at that scale), B's when comparing, and the project settings images depend on.
    uint64_t viewStamp(Engine& eng, Node* n, Node* b, double f, double sc, const std::string& layer);
    std::atomic<bool> revalPending_{false}, revalBusy_{false};  // cached frames an edit left to check
    bool revalStep(Engine& eng, double budgetMs);  // comp locked; true when all are checked
    void revalidateFrames();  // after an edit (exclusive lock held): cached frames it didn't change stay
    std::thread::id uiThread_;
    std::atomic<int64_t> passStartMs_{0};
    std::atomic<double> lastMs_{0};
    std::map<std::pair<std::string, double>, double> passMs_;  // (node, scale) -> last ms (worker only)
    bool shouldCancelPass() const;
    std::mutex resM_;
    ViewResult result_;

    // Channel queries for the properties panels (Shuffle), on their own thread
    // and engine so they never wait behind a viewer render.
    void infoLoop();
    std::unique_ptr<Engine> infoEngine_;
    std::unique_ptr<Engine> pickEngine_;  // colour picking (UI thread)
    // 3D viewer textures
    void texLoop();
    std::unique_ptr<Engine> texEngine_;
    std::thread tex_;
    std::mutex texM_;
    std::condition_variable texCv_;
    bool texQuit_ = false;
    bool texBusy_ = false;  // a texture is being made (under texM_)
    uint64_t texSerial_ = 0;
    std::map<std::string, std::shared_ptr<const Texture3D>> texCache_;
    std::map<std::string, std::pair<double, uint64_t>> texWant_;  // node -> (frame, hash)
    std::thread info_;
    std::mutex infoM_;
    std::condition_variable infoCv_;
    bool infoQuit_ = false;
    uint64_t infoGen_ = 0;  // bumped by every applied edit
    double chanFrame_ = 1;
    std::map<std::string, ChannelSet> chanCache_;
    std::map<std::string, NodeInfo> infoCache_;
    std::set<std::string> chanFresh_, chanWant_;  // channels only (cheap: the pipes' labels ask for every node)
    std::set<std::string> infoFresh_, infoWant_;  // the whole NodeInfo

    struct TrackResult {
        int op = 0;  // 0: set this key; 1: clear the tracked (not hand-placed) keys between frame and f2
        int track = -1;
        double frame = 0, x = 0, y = 0, score = 1;
        double a = 1, b = 0, c = 0, d = 1;
        double f2 = 0;
    };
    struct TrackPass;  // (App.cpp)
    struct PlanarResult {
        double frame, score;
        std::array<double, 9> h;
    };
    std::vector<PlanarResult> planarResults_;
    // CameraTracker results waiting for pollTracking: the tracks so far, a finished solve
    std::shared_ptr<json> camTracks_, camSolve_;
    std::shared_ptr<json> stabMotion_;  // a finished WarpStabilize analysis, for pollTracking
    void stabLoop(std::string node, int first, int last);
    std::shared_ptr<json> curveResult_;  // a finished CurveTool analysis (params to set), for pollTracking
    void curveToolLoop(std::string node, int first, int last);
    void camTrackLoop(std::string node, int first, int last);
    void camSolveLoop(std::string node, json tracks, json opts, int w, int h);
    // Tracking jobs run from `from` to each of `to` in turn (both ways: two of them, both from `from`).
    std::vector<double> trackEnds(int dir, bool all) const;
    void startTrackingTo(const std::string& node, std::vector<int> tracks, double from, std::vector<double> to);
    void startPlanarTo(const std::string& node, double from, std::vector<double> to);
    std::optional<double> trackHome_;  // where the timeline goes when the job ends (both ways: its start)
    void planarLoop(std::string node, double from, std::vector<double> to, double minScore);
    void trackRun(std::string node, std::vector<int> tracks, double from, std::vector<double> to,
                  std::vector<std::tuple<int, double, double>> segments);
    void beginTrackJob(const std::string& node, int total, const std::string& label, std::function<void()> fn);
    std::vector<TrackLive> trackLive_;
    double lastTrackView_ = 0;
    // background patches (trackerPatch)
    void patchLoop();
    std::thread patch_;
    std::mutex patchM_;
    std::condition_variable patchCv_;
    bool patchQuit_ = false;
    struct PatchReq {
        std::string key, tracker;
        double frame;
        Box box;
    };
    std::deque<PatchReq> patchQueue_;
    std::map<std::string, std::shared_ptr<const TrackPatch>> patchCache_;
    std::deque<std::string> patchOrder_;
    std::unique_ptr<Engine> patchEngine_;
    uint64_t patchSerial_ = 0;
    std::thread track_;
    std::atomic<bool> trackCancel_{false};
    std::mutex trackM_;
    TrackStatus trackStatus_;
    std::vector<TrackResult> trackResults_;
    std::vector<std::string> trackMessages_;
    std::unique_ptr<Engine> trackEngine_;

    void mlLoop(std::string node, std::string slot);
    std::thread ml_;
    std::atomic<bool> mlCancel_{false};
    std::mutex mlM_;
    MLExportStatus mlStatus_;
    std::vector<std::tuple<std::string, std::string, std::string, bool>> mlAttach_;  // node, slot, key, done
    std::unique_ptr<Engine> mlEngine_;
    double mlPollTime_ = 0;
    std::string mlGpuJob_;  // the job the worker was on at the last poll
    std::set<std::string> mlReported_;
    std::vector<std::string> mlMessages_;

    std::thread batch_;
    std::atomic<bool> batchCancel_{false};
    std::mutex batchM_;
    BatchStatus batchStatus_;

    // The viewer's cached frames in the process's memory budget (core/Memory.h): the last to give
    // memory back, oldest frames first, never the one shown last.
    size_t trimFrames(size_t want);
    memory::Pool framePool_{"viewer frames", memory::Refill::Shown,
                            [this] {
                                std::lock_guard<std::mutex> l(resM_);
                                return frameBytes_;
                            },
                            [this](size_t want) { return trimFrames(want); }};
};

}  // namespace strata::ui
