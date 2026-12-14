"""Entry point: python strata_ml_worker.py --home <ml home>  (Welder starts this for you)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _early_log():
    """Send output to --log before anything else is imported: an import that fails here (numpy, a DLL that
    won't load on a fresh machine) otherwise leaves worker.log empty and the worker gone without a word (#81)."""
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        path = argv[i + 1] if a == "--log" and i + 1 < len(argv) else a[6:] if a.startswith("--log=") else None
        if path:
            try:
                f = open(path, "a", buffering=1, encoding="utf-8")
            except OSError:
                return
            sys.stdout = sys.stderr = f
            return


if __name__ == "__main__":
    _early_log()
    print("[worker] starting: Python %s at %s" % (sys.version.split()[0], sys.executable), flush=True)
    try:
        from strata_ml.worker import main
    except BaseException:
        import traceback

        print("[worker] couldn't load the worker's Python packages:", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.exit(3)
    main()
