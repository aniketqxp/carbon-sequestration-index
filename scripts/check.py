"""The project's basic check. Work joins the current version only if nothing here stops passing.

    python scripts/check.py          everything
    python scripts/check.py "tests"
    python scripts/check.py "pages open"
"""
import functools
import http.server
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(*cmd, cwd=".", **env):
    """Run one command in the project and fail the check if it fails."""
    exe = shutil.which(str(cmd[0])) or str(cmd[0])
    subprocess.run([exe, *map(str, cmd[1:])], cwd=ROOT / cwd, env={**os.environ, "PYTHONUTF8": "1", **env}, check=True)


def python(*args, needs=(), requirements=None, version="3.13", cwd=".", **env):
    """Run Python with the packages it needs, in an environment of its own that uv keeps cached."""
    options = [x for n in needs for x in ("--with", n)] + (["--with-requirements", str(ROOT / requirements)] if requirements else [])
    run("uv", "run", "--quiet", "--no-project", "--python", version, *options, "python", *args, cwd=cwd, **env)


def browser():
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    found = [*sorted((local / "ms-playwright").glob("chromium-*/chrome-win*/chrome.exe"), reverse=True),
             Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
             Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"), Path("/usr/bin/chromium")]
    return next(str(p) for p in found if p.exists())


def page_opens(page="index.html", folder=".", text=None, wait_ms=4000):
    """Open a page in a hidden browser: it must show the text and raise no script error."""
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(ROOT / folder)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
            r = subprocess.run(
                [browser(), "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={profile}", "--enable-logging=stderr",
                 f"--virtual-time-budget={wait_ms}", "--dump-dom", f"http://127.0.0.1:{server.server_port}/{page}"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    finally:
        server.shutdown()
    errors = [line for line in r.stderr.splitlines() if "CONSOLE" in line and "Uncaught" in line]
    if errors:
        sys.exit(f"{page} raised an error: {errors[0][:500]}")
    if len(r.stdout) < 100 or (text and text not in r.stdout):
        sys.exit(f"{page} opened without {text or 'any content'!r}")
    print(f"ok: {page} opens")


def tests():
    python("-m", "pytest", "-q", "tests/test_demo.py", "tests/test_numerics.py", "tests/test_static_parity.py", needs=["numpy", "pandas", "matplotlib", "pytest"])


def pages_open():
    page_opens("carbon-static/index.html")
    page_opens("portfolio/index.html")


CHECKS = {"tests": tests, "pages open": pages_open}

if __name__ == "__main__":
    for name in sys.argv[1:] or CHECKS:
        try:
            CHECKS[name]()
        except (subprocess.SubprocessError, OSError) as error:
            sys.exit(f"check failed: {name}: {error}")
        print(f"check passed: {name}", flush=True)
