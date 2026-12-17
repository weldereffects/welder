#!/usr/bin/env bash
# The engine tests under a sanitizer: memory errors (ASan + UBSan) or data races (TSan) in the
# render caches, the cancel paths and the thread pools - where freezes and odd crashes come from -
# fail the run with the two stacks involved. Run by CI on every pull request (build.yml: sanitizers);
# locally:
#
#   tools/sanitize.sh asan|tsan [build dir]      (default build-asan / build-tsan)
#
# STRATA_TEST=<substring> runs only the matching tests, as with welder_tests itself. Known reports
# in code that isn't ours go in tools/sanitizers/*.supp, each with the reason.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KIND="${1:?asan or tsan}"
BUILD="${2:-$ROOT/build-$KIND}"
case "$KIND" in
  asan) FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-sanitize=vptr" ;;
  tsan) FLAGS="-fsanitize=thread" ;;
  *) echo "asan or tsan, not $KIND"; exit 2 ;;
esac
FLAGS="$FLAGS -fno-omit-frame-pointer -g"

cmake -G Ninja -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSTRATA_BUILD_UI=OFF \
  -DCMAKE_C_FLAGS="$FLAGS" -DCMAKE_CXX_FLAGS="$FLAGS" \
  -DCMAKE_EXE_LINKER_FLAGS="${FLAGS%% -fno-omit*}" -DCMAKE_SHARED_LINKER_FLAGS="${FLAGS%% -fno-omit*}" > "$BUILD.cmake.log" 2>&1 ||
  { tail -40 "$BUILD.cmake.log"; exit 1; }
cmake --build "$BUILD" --target welder_tests

SUPP="$ROOT/tools/sanitizers"
export ASAN_OPTIONS="detect_leaks=0:abort_on_error=0:halt_on_error=1:detect_stack_use_after_return=0:${ASAN_OPTIONS:-}"
export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1:suppressions=$SUPP/ubsan.supp:${UBSAN_OPTIONS:-}"
export TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1:history_size=4:suppressions=$SUPP/tsan.supp:${TSAN_OPTIONS:-}"
# (leaks: the app keeps a few on purpose - the GPU device, registries - so they're not checked)

LOG="$BUILD/sanitize.log"
set +e
"$BUILD/welder_tests" > "$LOG" 2>&1
STATUS=$?
set -e
grep -E "^(ok|FAIL)|checks, " "$LOG" | grep -E "FAIL|checks, " | tail -20 || true
if grep -qE "ERROR: (AddressSanitizer|LeakSanitizer)|WARNING: ThreadSanitizer|runtime error:" "$LOG"; then
  echo "---- $KIND found a problem:"
  grep -nE -m1 -B2 -A60 "ERROR: (AddressSanitizer|LeakSanitizer)|WARNING: ThreadSanitizer|runtime error:" "$LOG"
  exit 1
fi
if [ "$STATUS" -ne 0 ]; then
  echo "---- welder_tests failed under $KIND (exit $STATUS):"
  tail -60 "$LOG"
  exit "$STATUS"
fi
echo "$KIND: clean"
