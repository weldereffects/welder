// Saving a file without ever losing the copy already on disk.
#pragma once

#include <string>

namespace strata {

// Writes `text` to `path` through a uniquely named temporary file next to it, checks it, then swaps
// it in. If anything fails the file already at `path` is left exactly as it was and false comes
// back (with a reason in *err). With `backup`, the previous file is kept as `path`.bak first.
//
// A file that can't be replaced (locked on some network shares) is written in place only after a
// verified copy of the old one exists; if that write fails too, the old contents are put back.
bool safeWriteFile(const std::string& path, const std::string& text, std::string* err, bool backup = false);

}  // namespace strata
