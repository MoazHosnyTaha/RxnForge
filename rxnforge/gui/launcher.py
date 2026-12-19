"""Desktop window & local Uvicorn server launcher for RxnForge GUI."""

from __future__ import annotations

import argparse
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

from rxnforge.gui.app import create_app

_CHROME_CANDIDATES = (
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "brave-browser",
)


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _wait_for_server(url: str, timeout_s: float = 15.0) -> bool:
    health_url = f"{url.rstrip('/')}/api/health"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with opener.open(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def _find_chromium_binary() -> str | None:
    for name in _CHROME_CANDIDATES:
        found = shutil.which(name)
        if found:
            return found
    return None


def build_launcher_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rxnforge-gui",
        description="Launch the RxnForge Desktop GUI & Interactive 3D Pose Studio.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address (default: 127.0.0.1 for local-only security).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="TCP port (default: 0 = auto-select a free local port).",
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=None,
        help="Optional project directory to open automatically on startup.",
    )
    parser.add_argument(
        "--browser",
        action="store_true",
        help="Open in the default system web browser tab instead of an app window.",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Start the local GUI server without opening a browser window.",
    )
    return parser


def launch_gui(
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    project_dir: str | Path | None = None,
    use_browser: bool = False,
    no_open: bool = False,
) -> int:
    """Start local FastAPI/Uvicorn server and open the standalone desktop app window."""
    actual_port = port if port > 0 else _find_free_port(host)
    url = f"http://{host}:{actual_port}"
    shutdown_event = threading.Event()
    server_holder: list[uvicorn.Server] = []

    def _trigger_shutdown() -> None:
        shutdown_event.set()
        if server_holder:
            server_holder[0].should_exit = True

    app = create_app(
        default_project_dir=project_dir,
        shutdown_callback=_trigger_shutdown,
    )
    uvi_config = uvicorn.Config(
        app,
        host=host,
        port=actual_port,
        log_level="warning",
        access_log=False,
        timeout_graceful_shutdown=1,
    )
    server = uvicorn.Server(uvi_config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    server_holder.append(server)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    if not _wait_for_server(url, timeout_s=15.0):
        print(f"ERROR: RxnForge GUI server failed to start at {url}")
        server.should_exit = True
        return 1

    print(f"RxnForge GUI running at {url}")

    chrome_proc: subprocess.Popen[bytes] | None = None
    try:
        if no_open:
            while not shutdown_event.is_set() and thread.is_alive():
                time.sleep(0.3)
        elif use_browser:
            webbrowser.open(url)
            while not shutdown_event.is_set() and thread.is_alive():
                time.sleep(0.3)
        else:
            chrome_bin = _find_chromium_binary()
            if chrome_bin:
                profile_dir = (
                    Path.home() / ".local" / "share" / "rxnforge" / "chrome-profile"
                )
                profile_dir.mkdir(parents=True, exist_ok=True)
                cmd = [
                    chrome_bin,
                    f"--user-data-dir={profile_dir}",
                    f"--app={url}",
                    "--class=RxnForge",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--window-size=1480,920",
                ]
                chrome_proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                while (
                    chrome_proc.poll() is None
                    and not shutdown_event.is_set()
                    and thread.is_alive()
                ):
                    time.sleep(0.3)
                # Close Chrome if user clicked Shut Down Server inside the UI
                if chrome_proc.poll() is None:
                    chrome_proc.terminate()
            else:
                webbrowser.open(url)
                while not shutdown_event.is_set() and thread.is_alive():
                    time.sleep(0.3)
    except KeyboardInterrupt:
        print("\nShutting down RxnForge GUI...")
    finally:
        try:
            app.state.runner.cancel()
        except Exception:
            pass
        server.should_exit = True
        thread.join(timeout=2.0)
        if thread.is_alive():
            server.force_exit = True
            thread.join(timeout=2.0)
        if chrome_proc is not None and chrome_proc.poll() is None:
            chrome_proc.terminate()

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_launcher_parser()
    args = parser.parse_args(argv)
    return launch_gui(
        host=args.host,
        port=args.port,
        project_dir=args.project_dir,
        use_browser=args.browser,
        no_open=args.no_open,
    )


if __name__ == "__main__":
    raise SystemExit(main())
