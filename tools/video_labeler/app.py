#!/usr/bin/env python3
"""Weather Labeler as a desktop app: own window, everything stored in ``WeatherLabeler-data`` next to the app.

    python app.py                      # from source (pip install -r requirements-app.txt)
    python app.py --browser            # use the default browser instead of an app window
    python app.py --self-test out.json # used by CI on the packaged macOS and Windows builds
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

import labeler as core

NAME = "WeatherLabeler"
PORT = 8765
FROZEN = bool(getattr(sys, "frozen", False))


def app_folder() -> Path:
    """The folder a person sees the app in."""
    if not FROZEN:
        return Path(__file__).resolve().parent
    exe = Path(sys.executable).resolve()
    return exe.parents[3] if sys.platform == "darwin" and ".app/Contents/MacOS" in exe.as_posix() else exe.parent


def data_folder() -> Path:
    here = app_folder() / core.DATA_DIR
    try:
        here.mkdir(exist_ok=True)
        probe = here / ".write-test"
        probe.write_text("")
        probe.unlink()
        return here
    except OSError:                              # e.g. Program Files: keep working, the path is shown in the app
        return Path.home() / core.DATA_DIR


def message_page(text: str) -> str:
    return ("<body style='background:#14171a;color:#e8ecee;font:16px/1.6 system-ui;padding:40px;white-space:pre-wrap;user-select:text'>"
            + text.replace("&", "&amp;").replace("<", "&lt;"))


class Api:
    """Called from the page: native file dialogs give real paths, so a video never has to be copied."""

    def pick(self, kind: str) -> list[str]:
        import webview
        name, ext = {"model": ("Model YOLO", {".pt"}), "image": ("Images", core.IMAGE_EXT), "video": ("Video", core.VIDEO_EXT)}[kind]
        types = (f"{name} (" + ";".join("*" + e for e in sorted(ext)) + ")", *([] if kind == "model" else ["All files (*.*)"]))
        got = webview.windows[0].create_file_dialog(webview.FileDialog.OPEN, allow_multiple=kind != "model", file_types=types)
        return list(got or [])


def show(title: str, **where) -> None:
    import webview
    webview.create_window(title, width=1360, height=860, min_size=(900, 600), text_select=True, **where)
    webview.start(private_mode=False, storage_path=str(data_folder() / ".window"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--browser", action="store_true")
    ap.add_argument("--self-test", type=Path)
    a = ap.parse_args()
    if a.self_test:
        return self_test(a.self_test)
    if FROZEN and "/AppTranslocation/" in sys.executable:
        # macOS runs a freshly downloaded app from a random read-only copy, so results could not be kept beside it.
        show(NAME, html=message_page(
            "macOS đang chạy app từ một bản tạm, nên app chưa lưu được dữ liệu cạnh nó.\n\n"
            "Hãy đóng cửa sổ này, mở Terminal, gõ dòng sau (có dấu cách ở cuối), kéo thư mục WeatherLabeler vào rồi bấm Enter:\n\n"
            "xattr -dr com.apple.quarantine \n\nSau đó mở lại app."))
        return 1
    data = data_folder()
    if FROZEN or sys.stdout is None:             # a windowed app has no console; ultralytics still wants to print
        sys.stdout = sys.stderr = open(data / "app.log", "w", encoding="utf-8", buffering=1)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(data / ".ultralytics"))
    try:
        srv = core.make_server(core.Workspace(data), PORT)
    except OSError:
        text = f"{NAME} đang mở ở một cửa sổ khác. Hãy dùng cửa sổ đó, hoặc đóng nó rồi mở lại."
        if a.browser:
            print(text)
        else:
            show(NAME, html=message_page(text))
        return 1
    url = f"http://127.0.0.1:{PORT}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    if not a.browser:
        try:
            show(NAME, url=url, js_api=Api())
            time.sleep(1)                        # let a save that was on its way finish
            return 0
        except Exception:  # noqa: BLE001 - no web view on this machine: the browser does the same job
            traceback.print_exc()
    webbrowser.open(url)
    print(f"Mở {url}. Bấm Ctrl+C để tắt.")
    threading.Event().wait()
    return 0


# ------------------------------------------------------------------ self test
def self_test(out: Path) -> int:
    """Real flow inside the packaged app: window, cut, sample model, pre-label, export, view. Writes a JSON report."""
    report: dict = {"platform": sys.platform, "frozen": FROZEN, "data_folder": str(data_folder()), "steps": {}}
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            os.environ["YOLO_CONFIG_DIR"] = str(root / "cfg")
            srv = core.make_server(core.Workspace(root / "ws"), 0)
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            threading.Thread(target=srv.serve_forever, daemon=True).start()

            def call(method: str, path: str, body=None):
                req = urllib.request.Request(url + path, method=method, headers={"X-Labeler": "1"},
                                             data=None if body is None else json.dumps(body).encode())
                with urllib.request.urlopen(req, timeout=60) as r:
                    return json.loads(r.read())

            def job(path: str, body: dict) -> str:
                call("POST", path, body)
                while (j := call("GET", "/api/job"))["running"]:
                    time.sleep(.2)
                if j["error"]:
                    raise RuntimeError(j["error"])
                return j["message"]

            import ultralytics
            photo = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
            clip = root / "bus clip.mp4"
            p = core.run_ffmpeg(["-y", "-loop", "1", "-i", str(photo), "-t", "5", "-r", "10", "-vf", "scale=810:1080", "-pix_fmt", "yuv420p", str(clip)])
            if not clip.exists():
                raise RuntimeError(p.stderr.decode("utf-8", "replace")[-500:])
            vid = call("POST", "/api/videos", {"path": str(clip)})["id"]
            steps = report["steps"]
            steps["cut"] = job("/api/cut", {"video": vid, "every": 2, "tags": {"weather": "rain"}})
            got = call("POST", "/api/images", {"path": str(photo)})                      # Pillow is in the package
            steps["photo"] = got["added"]
            call("DELETE", f"/api/videos/{got['id']}", {})
            ids = [f["id"] for f in call("GET", "/api/state")["frames"]]
            call("POST", "/api/frames", {"ids": ids, "set": {"status": "todo"}})        # keep the photos
            steps["model"] = job("/api/models", {"sample": "yolo26n.pt"})
            steps["prelabel"] = job("/api/prelabel", {"model": "yolo26n.pt"})
            frames = call("GET", "/api/state")["frames"]
            steps["boxes"] = [[b["cls"] for b in f["boxes"]] for f in frames]
            if len(frames) != 3 or not all(1 in b for b in steps["boxes"]):
                raise RuntimeError("the bus was not found in every frame")
            call("POST", f"/api/videos/{vid}", {"split": "train"})
            call("POST", "/api/frames", {"ids": [f["id"] for f in frames], "set": {"status": "done"}})
            steps["export"] = job("/api/export", {"ignore": "mask"})
            steps["results"] = call("GET", "/api/results")[0]["images"]
            steps["window"] = window_test(url)
        report["ok"] = steps["results"] == 3 and steps["photo"] and steps["window"].get("tabs") == 5 and steps["window"].get("native") is True \
            and steps["window"].get("shown") == 3
    except Exception:  # noqa: BLE001
        report.update(ok=False, error=traceback.format_exc())
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    return 0 if report["ok"] else 1


def window_test(url: str) -> dict:
    import webview
    got: dict = {}
    win = webview.create_window(NAME, url, js_api=Api(), width=1360, height=860)

    def look():
        try:
            for _ in range(60):
                time.sleep(.5)
                if win.evaluate_js("document.querySelectorAll('.vitem').length"):
                    break
            got["video_plays"] = win.evaluate_js("(document.querySelector('.vitem').click(), !!document.querySelector('#player'))")
            time.sleep(3)
            got["video_width"] = win.evaluate_js("document.querySelector('#player').videoWidth")
            win.evaluate_js("document.querySelector('[data-tab=out]').click()")
            time.sleep(3)
            got["tabs"] = win.evaluate_js("document.querySelectorAll('.tab').length")
            got["native"] = win.evaluate_js("!!native()")
            got["shown"] = win.evaluate_js("[...document.querySelectorAll('.th.rs img')].filter(i=>i.naturalWidth).length")
        except Exception:  # noqa: BLE001
            got["error"] = traceback.format_exc()
        win.destroy()

    threading.Timer(90, lambda: os._exit(3)).start()       # a stuck window must not hang CI
    webview.start(look)
    return got


if __name__ == "__main__":
    multiprocessing.freeze_support()
    code = main()
    sys.stdout and sys.stdout.flush()
    os._exit(code)                                         # a running job must not keep a closed app alive
