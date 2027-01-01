// Network drives as their real (UNC) paths: S:\shots\a.exr -> \\server\share\shots\a.exr
//
// A mapped drive letter only means something on a machine that maps it the
// same way; render farms and pipeline tools want the server path. Paths
// picked in the file browser, dropped on the window or typed into a file knob
// go through toUnc (when the preference is on), and "Convert network drive
// paths to UNC" rewrites a whole script's.
#pragma once

#include <functional>
#include <string>
#include <vector>

namespace strata {
class Comp;
}

namespace strata::netpath {

// What a drive letter is mapped to ("\\server\share"), or "" for a local drive / no mapping.
// Windows: WNetGetConnection. Elsewhere: nothing (tests install their own).
using Resolver = std::function<std::string(char drive)>;
Resolver& resolver();

// The UNC form of a path on a mapped drive; any other path comes back as it was. The
// separators after the server follow the path's own ('/' stays '/').
std::string toUnc(const std::string& path);

// The preference (Edit > Preferences): paths coming in get the UNC form. On by default.
bool& enabled();
inline std::string maybeUnc(const std::string& path) { return enabled() ? toUnc(path) : path; }

// Rewrites every drive-letter path in the comp's node knobs (and the project directory)
// that's on a mapped drive. Returns how many it changed.
int convertComp(Comp& c);

// UNC browsing (#184). "\\server" or "\\server\" (either slash) names a server, not a folder:
// returns the server's name, or "" for any other path.
std::string uncServer(const std::string& path);
// "\\server\share" or "\\server\share\" (either slash): a share's root.
bool isUncShareRoot(const std::string& path);
// The disk shares a server offers, as "\\server\share" paths (hidden $ shares left out).
// Windows: WNetEnumResource. Elsewhere: none.
std::vector<std::string> listShares(const std::string& server);
// Is `path` a folder? Unlike std::filesystem with the MinGW runtime, this is true for a
// share's root ("\\NAS\d\", which stat() refuses) and for a server ("\\NAS", which has shares).
bool isDirectory(const std::string& path);
// Is `path` (it, or the nearest folder above it that exists) on a network share rather than a disk of this machine?
bool onNetwork(const std::string& path);

// std::filesystem with the MinGW runtime takes the first slash of "\\server\share" for a drive's root
// and drops the other whenever it rebuilds a path (generic_string, lexically_normal), which leaves
// "/server/share": a folder on the current drive (#235). These keep both.
std::string genericPath(const std::string& path);  // '\' as '/' on Windows, nothing else changed
// `rebuilt` (made from `path`) with the leading slash it lost put back.
std::string keepUncRoot(const std::string& path, std::string rebuilt);
// "//server/share" in lower case for a path on a share, "" for any other.
std::string uncShareOf(const std::string& path);

}  // namespace strata::netpath
