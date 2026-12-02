#!/usr/bin/env python3
"""Build the welderfx.com page: one self-contained index.html, ready to upload.

  python3 tools/build_website.py --donate-url URL [--version 0.3.0] [-o dist/website/index.html]

website/index.html is the source. The build replaces
  @@IMG name@@     with website/img/<name>.webp as a data: URI (the page is a single file),
  @@VERSION@@      with --version (default: the project version in CMakeLists.txt),
  @@DONATE_URL@@   with --donate-url (or $WELDER_DONATE_URL); it isn't kept in the repository.
The page loads only Google Fonts from outside; /img/og.jpg and the favicons stay on the server.
"""
import argparse, base64, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def project_version():
    with open(os.path.join(ROOT, "CMakeLists.txt"), encoding="utf-8") as f:
        m = re.search(r"project\s*\(\s*\w+\s+VERSION\s+([0-9.]+)", f.read())
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--donate-url", default=os.environ.get("WELDER_DONATE_URL"))
    ap.add_argument("--version", default=project_version())
    ap.add_argument("-o", "--out", default=os.path.join(ROOT, "dist", "website", "index.html"))
    a = ap.parse_args()
    if not a.donate_url:
        sys.exit("build_website: pass --donate-url (or set WELDER_DONATE_URL)")
    if not a.version:
        sys.exit("build_website: no version found; pass --version")

    src_dir = os.path.join(ROOT, "website")
    with open(os.path.join(src_dir, "index.html"), encoding="utf-8") as f:
        html = f.read()

    def img(m):
        path = os.path.join(src_dir, "img", m.group(1) + ".webp")
        with open(path, "rb") as f:
            return "data:image/webp;base64," + base64.b64encode(f.read()).decode("ascii")

    html = re.sub(r"@@IMG ([\w-]+)@@", img, html)
    html = html.replace("@@VERSION@@", a.version)
    html = html.replace("@@DONATE_URL@@", a.donate_url.replace("&", "&amp;"))
    left = re.findall(r"@@[A-Z_ ][^@]*@@", html)
    if left:
        sys.exit(f"build_website: unreplaced tokens: {sorted(set(left))}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"{a.out}: {len(html) // 1024} KB, version {a.version}")


if __name__ == "__main__":
    main()
