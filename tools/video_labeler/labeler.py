#!/usr/bin/env python3
"""Local tool to cut weather videos into frames, review / manage them, fix the boxes and export YOLO labels.

    python app.py                                     # the desktop app (own window, model and result folders)
    python labeler.py [--workspace DIR]               # same thing in the browser, standard library + ffmpeg only
    python labeler.py prelabel --weights best.pt      # draw first boxes from the command line (e.g. on a GPU)

Needs Python >= 3.9 and ffmpeg (on PATH, or ``pip install imageio-ffmpeg``). ``ultralytics`` only to run models.
Workspace: ``labels.db`` (all labels), ``videos/``, ``frames/``, ``thumbs/``, ``models/``, ``results/``, ``backups/``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

HERE = Path(__file__).resolve().parent
DATA_DIR = "WeatherLabeler-data"
OLD_WORKSPACE = Path("~/weather-labels")   # default of the first, script-only version
SAMPLE_MODELS = {"yolo26n.pt": "nhanh, 6 MB", "yolo26l.pt": "chính xác hơn, 53 MB"}       # COCO checkpoints
SAMPLE_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}   # no console flash per ffmpeg call
VERSION = "1.3.0"
CLASSES = ["Car", "LargeVehicle", "TrafficLight", "TrafficSign"]   # 0 and 1 keep the ids of data-v6 (car2-v1)
CLASS_MAP = "car2-light-sign-v1"
IGNORE = -1                                # region where vehicles cannot be told apart
WEATHER = {"clear": "benign", "rain": "rain", "fog": "fog", "snow": "snow"}   # pool -> weather_protocol
MULTIHOT = {"benign": [1, 0, 0, 0], "rain": [0, 1, 0, 0], "fog": [0, 0, 1, 0], "snow": [0, 0, 0, 1]}
TIMEOFDAY = ["daytime", "night", "dawn/dusk"]
SPLITS = ["train", "val", "test"]
STATUS = ["cut", "todo", "done", "rejected"]   # just cut -> photo kept, needs labels -> labels approved
VIDEO_EXT = {".mp4", ".webm", ".mkv", ".mov", ".m4v", ".avi"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MIN_BOX = 2.0                              # px, same rule as data-v6
# class names of COCO, BDD100K and the team's own models, compared without case, spaces, - and _
NAME_TO_CLASS = {"car": 0, "largevehicle": 1, "truck": 1, "bus": 1, "trafficlight": 2, "trafficsign": 3, "stopsign": 3}

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos(
  id TEXT PRIMARY KEY, path TEXT NOT NULL, title TEXT DEFAULT '', channel TEXT DEFAULT '', url TEXT DEFAULT '',
  license TEXT DEFAULT '', notes TEXT DEFAULT '', split TEXT DEFAULT '', duration REAL DEFAULT 0, created REAL,
  kind TEXT DEFAULT 'video');
CREATE TABLE IF NOT EXISTS frames(
  id TEXT PRIMARY KEY, video_id TEXT NOT NULL REFERENCES videos(id), t REAL NOT NULL, width INT, height INT,
  status TEXT DEFAULT 'todo', weather TEXT DEFAULT '', severity TEXT DEFAULT '', timeofday TEXT DEFAULT '',
  boxes TEXT DEFAULT '[]', touched INT DEFAULT 0, prelabel TEXT DEFAULT '', updated REAL,
  nclasses INT DEFAULT 2, name TEXT DEFAULT '');
CREATE INDEX IF NOT EXISTS frames_video ON frames(video_id, t);
CREATE TABLE IF NOT EXISTS marks(video_id TEXT NOT NULL, ms INT NOT NULL, weather TEXT DEFAULT '', timeofday TEXT DEFAULT '',
  PRIMARY KEY(video_id, ms));
CREATE TABLE IF NOT EXISTS models(name TEXT PRIMARY KEY, classes TEXT NOT NULL, mapping TEXT NOT NULL, added REAL);
"""


class UserError(ValueError):
    """Shown to the user as is (HTTP 400)."""


# ------------------------------------------------------------------ ffmpeg
def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise UserError("Chưa có ffmpeg. Chạy: pip install imageio-ffmpeg") from None


def run_ffmpeg(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([ffmpeg_exe(), "-hide_banner", "-nostdin", *args], capture_output=True, **NO_WINDOW)


def probe_duration(path: Path) -> float:
    err = run_ffmpeg(["-i", str(path)]).stderr.decode("utf-8", "replace")
    if "Video:" not in err:
        raise UserError(f"ffmpeg không đọc được phần hình của {path.name}")
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0


def jpeg_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker == 0xFF:
            i += 1
        elif 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            h, w = struct.unpack(">HH", data[i + 5:i + 9])
            return w, h
        else:
            i += 2 + struct.unpack(">H", data[i + 2:i + 4])[0]
    raise UserError(f"Ảnh hỏng: {path.name}")


def grab(video: Path, t: float, image: Path, thumb: Path) -> bool:
    """Write the frame at ``t`` and its thumbnail; False past the end of the video."""
    run_ffmpeg(["-y", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(video),
                "-map", "0:v:0", "-frames:v", "1", "-q:v", "2", "-pix_fmt", "yuvj420p", str(image),
                "-map", "0:v:0", "-frames:v", "1", "-vf", "scale=384:-2", "-q:v", "5", "-pix_fmt", "yuvj420p", str(thumb)])
    if all(p.exists() and p.stat().st_size for p in (image, thumb)):
        return True
    image.unlink(missing_ok=True)
    thumb.unlink(missing_ok=True)
    return False


def sample_times(every: float, end: float, start: float = 0) -> list[float]:
    """start, start + every, start + 2 * every ... before ``end``, so two ranges that touch never share a frame."""
    every, start = float(every), max(0.0, float(start))
    if not every >= 0.1:
        raise UserError("Khoảng cách giữa hai ảnh phải từ 0,1 giây")
    if not end > 0:
        raise UserError("Không đọc được độ dài video, hãy tự đánh dấu chỗ cắt")
    if not start < end:
        raise UserError("Điểm cuối của khoảng cắt phải nằm sau điểm đầu và trong video")
    times = [round(start + i * every, 3) for i in range(int((end - start) / every + 1e-6) + 1)]
    return [t for t in times if t < end]


# ------------------------------------------------------------------ boxes
def clean_boxes(boxes: list, w: int, h: int) -> list[dict]:
    out = []
    for b in boxes:
        x1, x2 = sorted((float(b["x1"]), float(b["x2"])))
        y1, y2 = sorted((float(b["y1"]), float(b["y2"])))
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
        cls = int(b["cls"])
        if cls not in (IGNORE, *range(len(CLASSES))):
            raise UserError(f"Lớp không hợp lệ: {cls}")
        if not (x2 - x1 >= MIN_BOX and y2 - y1 >= MIN_BOX):
            continue
        box = {"x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1), "cls": cls,
               "difficult": bool(b.get("difficult")) and cls != IGNORE, "src": "model" if b.get("src") == "model" else "human"}
        if b.get("score") is not None:
            box["score"] = round(float(b["score"]), 3)
        out.append(box)
    return out


# ------------------------------------------------------------------ models
def load_yolo(path: Path):
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")      # never pip install from inside the app
    os.environ.setdefault("YOLO_OFFLINE", "true")
    try:
        from ultralytics import YOLO
    except ImportError:
        raise UserError("Bản chạy bằng Python cần cài thêm: pip install ultralytics") from None
    return YOLO(str(path))


def guess_mapping(classes: dict[str, str]) -> dict[str, int]:
    keys = {i: re.sub(r"[\s_-]+", "", n.lower()) for i, n in classes.items()}
    return {i: NAME_TO_CLASS[k] for i, k in keys.items() if k in NAME_TO_CLASS}


def open_folder(path: Path) -> None:
    if os.name == "nt":
        os.startfile(path)  # noqa: S606 - opens Explorer
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)


# ------------------------------------------------------------------ workspace
class Workspace:
    def __init__(self, root: Path):
        self.root = root.expanduser().resolve()
        for d in ("videos", "frames", "thumbs", "models", "results", "backups", "incoming"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "labels.db"
        if self.db_path.exists():
            self.backup()
        with self.db() as c:
            c.executescript(SCHEMA)
            self.migrate(c)

    @staticmethod
    def migrate(c) -> None:
        """Bring a database of an older version up to date. Its unused ``severity`` column (up to 1.1) is kept."""
        if "weather" not in {r[1] for r in c.execute("PRAGMA table_info(marks)")}:
            for k in ("weather", "timeofday"):
                c.execute(f"ALTER TABLE marks ADD COLUMN {k} TEXT DEFAULT ''")
        # Photos added from disk live in a source of kind 'images'; frames.name is their file name.
        for table, col, value in (("videos", "kind", "video"), ("frames", "name", "")):
            if col not in {r[1] for r in c.execute(f"PRAGMA table_info({table})")}:
                c.execute(f"ALTER TABLE {table} ADD COLUMN {col} TEXT DEFAULT '{value}'")
        # 1.0 had two classes. nclasses = how many classes a person looked for in a frame.
        if "nclasses" not in {r[1] for r in c.execute("PRAGMA table_info(frames)")}:
            c.execute("ALTER TABLE frames ADD COLUMN nclasses INT DEFAULT 2")
            c.execute("UPDATE frames SET touched=1 WHERE status='done'")
            c.execute("UPDATE frames SET nclasses=? WHERE status<>'done' AND touched=0", (len(CLASSES),))
            for name, classes, mapping in c.execute("SELECT name, classes, mapping FROM models").fetchall():
                extra = {i: k for i, k in guess_mapping(json.loads(classes)).items() if k >= 2}
                c.execute("UPDATE models SET mapping=? WHERE name=?", (json.dumps({**json.loads(mapping), **extra}), name))
        # Up to 1.2 one approval covered photo and labels. Approved without any box or model = only the photo was approved.
        if c.execute("PRAGMA user_version").fetchone()[0] < 3:
            blank = "boxes='[]' AND COALESCE(prelabel,'')=''"
            c.execute(f"UPDATE frames SET status='cut' WHERE status='todo' AND touched=0 AND {blank}")
            c.execute(f"UPDATE frames SET status='todo', touched=0, nclasses=? WHERE status='done' AND {blank}", (len(CLASSES),))
            c.execute("PRAGMA user_version=3")

    @contextmanager
    def db(self):
        c = sqlite3.connect(self.db_path, timeout=30)
        c.row_factory = sqlite3.Row
        try:
            with c:
                yield c
        finally:
            c.close()

    def backup(self, keep: int = 10) -> None:
        dst = sqlite3.connect(self.root / "backups" / time.strftime("labels-%Y%m%d-%H%M%S.db"))
        with self.db() as src:
            src.backup(dst)
        dst.close()
        for old in sorted((self.root / "backups").glob("labels-*.db"))[:-keep]:
            old.unlink()

    def image(self, f) -> Path:
        return self.root / "frames" / f["video_id"] / f"{f['id']}.jpg"

    def thumb(self, f) -> Path:
        return self.root / "thumbs" / f["video_id"] / f"{f['id']}.jpg"

    def video(self, vid: str) -> dict:
        with self.db() as c:
            r = c.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
        if not r:
            raise UserError("Không tìm thấy video")
        return dict(r)

    def video_file(self, v: dict) -> Path:
        if v["kind"] == "images":
            raise UserError("Nguồn này là ảnh có sẵn, không có video để cắt")
        p = Path(v["path"])
        p = p if p.is_absolute() else self.root / p
        if not p.is_file():
            raise UserError(f"Không thấy file video {p}. Ảnh và nhãn đã cắt vẫn còn.")
        return p

    # -------------------------------------------------------------- videos
    def add_video(self, path: str) -> str:
        p = Path(path.strip().strip("'\"")).expanduser()
        p = (p if p.is_absolute() else self.root / p).resolve()
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXT:
            raise UserError(f"Không phải file video: {p}")
        duration = probe_duration(p)
        stored = p.relative_to(self.root).as_posix() if self.root in p.parents else str(p)
        info = {}
        side = p.with_name(p.stem + ".info.json")      # written by yt-dlp --write-info-json
        if side.is_file():
            try:
                info = json.loads(side.read_text("utf-8"))
            except ValueError:
                info = {}
        base = re.sub(r"[^A-Za-z0-9_-]+", "_", p.stem).strip("_")[:60] or "video"
        if base.startswith("-"):
            base = "v" + base
        with self.db() as c:
            if c.execute("SELECT 1 FROM videos WHERE path=?", (stored,)).fetchone():
                raise UserError("Video này đã có trong danh sách")
            taken = {r[0].lower() for r in c.execute("SELECT id FROM videos")}   # macOS file names ignore case
            vid, n = base, 2
            while vid.lower() in taken:
                vid, n = f"{base}_{n}", n + 1
            channel = str(info.get("channel") or info.get("uploader") or "")
            c.execute("INSERT INTO videos(id,path,title,channel,url,license,split,duration,created) VALUES(?,?,?,?,?,?,?,?,?)",
                      (vid, stored, str(info.get("title") or p.stem), channel, str(info.get("webpage_url") or ""),
                       str(info.get("license") or ""), self._channel_split(c, channel), duration, time.time()))
        return vid

    @staticmethod
    def _channel_split(c, channel: str) -> str:
        r = c.execute("SELECT split FROM videos WHERE channel=? AND channel<>'' AND split<>'' LIMIT 1", (channel,)).fetchone()
        return r[0] if r else ""

    def update_video(self, vid: str, d: dict) -> None:
        old = self.video(vid)
        new = {k: str(d.get(k, old[k])).strip() for k in ("title", "channel", "url", "license", "notes", "split")}
        if new["split"] not in ("", *SPLITS):
            raise UserError("Tập không hợp lệ")
        with self.db() as c:
            if new["channel"] != old["channel"] and "split" not in d:
                new["split"] = self._channel_split(c, new["channel"]) or new["split"]
            c.execute("UPDATE videos SET title=:title,channel=:channel,url=:url,license=:license,notes=:notes,split=:split "
                      "WHERE id=:id", {**new, "id": vid})
            if new["channel"]:       # a whole channel stays in one split: same car, camera and area
                c.execute("UPDATE videos SET split=? WHERE channel=?", (new["split"], new["channel"]))

    def list_videos(self) -> list[dict]:
        with self.db() as c:
            rows = [dict(r) for r in c.execute(
                "SELECT v.*, COUNT(f.id) n, COALESCE(SUM(f.status='done'),0) done, COALESCE(SUM(f.status='rejected'),0) rejected "
                "FROM videos v LEFT JOIN frames f ON f.video_id=v.id GROUP BY v.id ORDER BY v.created")]
        for r in rows:
            p = Path(r["path"])
            r["marks"] = self.marks(r["id"])
            r["in_workspace"] = r["kind"] == "video" and not p.is_absolute()
            p = p if p.is_absolute() else self.root / p
            r["exists"] = p.is_file()
            r["bytes"] = p.stat().st_size if r["exists"] else 0
        return rows

    def delete_video(self, vid: str, keep_frames: bool) -> None:
        """Only files inside the workspace are removed; a video added by path stays where it is."""
        v = self.video(vid)
        if v["kind"] == "images":
            if keep_frames:
                raise UserError("Nguồn này không có file video")
        elif not Path(v["path"]).is_absolute():
            try:
                (self.root / v["path"]).unlink(missing_ok=True)
            except PermissionError:            # Windows: the player still holds the file
                raise UserError("File video đang được mở. Đợi vài giây rồi thử lại") from None
        elif keep_frames:
            raise UserError("Video nằm ngoài thư mục làm việc nên tool không xoá")
        if keep_frames:
            return
        with self.db() as c:
            c.execute("DELETE FROM frames WHERE video_id=?", (vid,))
            c.execute("DELETE FROM marks WHERE video_id=?", (vid,))
            c.execute("DELETE FROM videos WHERE id=?", (vid,))
        for d in ("frames", "thumbs"):
            shutil.rmtree(self.root / d / vid, ignore_errors=True)

    # -------------------------------------------------------------- frames
    def cut_every(self, job: "Job", vid: str, every: float, tags: dict, start: float = 0, end=None) -> str:
        """Automatic: one frame every ``every`` seconds from ``start`` to ``end`` (default: the whole video)."""
        duration = self.video(vid)["duration"]
        end = duration if end is None else min(float(end), duration or float(end))
        return self._cut(job, vid, [(t, tags) for t in sample_times(every, end, start)])

    def cut_marks(self, job: "Job", vid: str) -> str:
        """Manual: only the points the person marked, each with the tags chosen when it was marked."""
        points = [(m["ms"] / 1000, m) for m in self.marks(vid)]
        if not points:
            raise UserError("Chưa đánh dấu chỗ cắt nào")
        msg = self._cut(job, vid, points)
        if not job.cancelled:
            with self.db() as c:
                c.execute("DELETE FROM marks WHERE video_id=?", (vid,))
        return msg

    def marks(self, vid: str) -> list[dict]:
        with self.db() as c:
            return [dict(r) for r in c.execute("SELECT ms, weather, timeofday FROM marks WHERE video_id=? ORDER BY ms", (vid,))]

    def set_marks(self, vid: str, marks: list) -> None:
        self.video(vid)
        for m in marks:
            self._check_tags(m)
        rows = {max(0, int(m["ms"])): (m.get("weather", ""), m.get("timeofday", "")) for m in marks}
        with self.db() as c:
            c.execute("DELETE FROM marks WHERE video_id=?", (vid,))
            c.executemany("INSERT INTO marks(video_id, ms, weather, timeofday) VALUES(?,?,?,?)", [(vid, ms, *t) for ms, t in rows.items()])

    def add_image(self, path: Path, name: str, source: str = "") -> dict:
        """Copy one photo from disk into ``source`` (empty = a new one, made once a photo is readable).

        Stored as an upright RGB JPEG without EXIF, so every program sees the same pixels and no GPS is exported.
        """
        try:
            from PIL import Image, ImageOps
        except ImportError:
            raise UserError("Chưa có Pillow. Chạy: pip install pillow") from None
        if Path(name).suffix.lower() not in IMAGE_EXT or not path.is_file():
            raise UserError(f"Không phải file ảnh: {name}")
        if source and self.video(source)["kind"] != "images":
            raise UserError("Chỉ thêm ảnh được vào nguồn ảnh có sẵn")
        digest = hashlib.sha1(path.read_bytes()).hexdigest()[:12]
        with self.db() as c:
            if c.execute("SELECT 1 FROM frames WHERE substr(id, -13)=?", ("_" + digest,)).fetchone():
                return {"id": source, "added": False}
        try:
            with Image.open(path) as im:
                plain = im.format == "JPEG" and im.mode == "RGB" and not im.getexif()
                img = ImageOps.exif_transpose(im).convert("RGB")
        except Exception:  # noqa: BLE001 - Pillow raises many kinds for broken files
            raise UserError(f"Không đọc được ảnh {name}") from None
        if min(img.size) < 32:
            raise UserError(f"Ảnh quá nhỏ: {name}")
        with self.db() as c:
            if not source:
                now = time.localtime()
                base = source = time.strftime("anh_%Y%m%d-%H%M%S", now)
                n = 2
                while c.execute("SELECT 1 FROM videos WHERE id=?", (source,)).fetchone():
                    source, n = f"{base}_{n}", n + 1
                c.execute("INSERT INTO videos(id,path,title,kind,created) VALUES(?,'',?,'images',?)",
                          (source, time.strftime("Ảnh thêm %d/%m %H:%M", now), time.time()))
        f = {"id": f"{source}_{digest}", "video_id": source}
        for p in (self.image(f), self.thumb(f)):
            p.parent.mkdir(parents=True, exist_ok=True)
        if plain:
            shutil.copyfile(path, self.image(f))
        else:
            img.save(self.image(f), "JPEG", quality=95, subsampling=0)
        small = img.copy()
        small.thumbnail((384, 384 * 4))
        small.save(self.thumb(f), "JPEG", quality=85)
        with self.db() as c:
            added = c.execute("INSERT OR IGNORE INTO frames(id,video_id,t,width,height,status,updated,nclasses,name) "
                              "SELECT ?,?,COALESCE(MAX(t),-1)+1,?,?,'cut',?,?,? FROM frames WHERE video_id=?",
                              (f["id"], source, *img.size, time.time(), len(CLASSES), Path(name).name, source)).rowcount
        return {"id": source, "added": bool(added)}

    def _cut(self, job: "Job", vid: str, points: list) -> str:
        """``points``: (second, tags) pairs."""
        src = self.video_file(self.video(vid))
        for _, tags in points:
            self._check_tags(tags)
        job.total = len(points)
        for d in ("frames", "thumbs"):
            (self.root / d / vid).mkdir(parents=True, exist_ok=True)
        with self.db() as c:
            have = {r[0] for r in c.execute("SELECT id FROM frames WHERE video_id=?", (vid,))}
        added = old = failed = 0
        for t, tags in points:
            if job.cancelled:
                break
            f = {"id": f"{vid}_{round(t * 1000):08d}", "video_id": vid}
            if f["id"] in have:                  # cutting again never touches existing labels
                old += 1
            elif not grab(src, t, self.image(f), self.thumb(f)):
                failed += 1
            else:
                w, h = jpeg_size(self.image(f))
                with self.db() as c:
                    c.execute("INSERT INTO frames(id,video_id,t,width,height,status,weather,timeofday,updated,nclasses) VALUES(?,?,?,?,?,'cut',?,?,?,?)",
                              (f["id"], vid, t, w, h, tags.get("weather", ""), tags.get("timeofday", ""), time.time(),
                               len(CLASSES)))
                added += 1
            job.done += 1
        msg = f"Đã thêm {added} ảnh"
        if old:
            msg += f", {old} ảnh đã có từ trước nên giữ nguyên"
        if failed:
            msg += f", {failed} vị trí không đọc được"
        return msg

    @staticmethod
    def _check_tags(d: dict) -> None:
        for key, allowed in (("weather", WEATHER), ("timeofday", TIMEOFDAY)):
            if d.get(key, "") not in ("", *allowed):
                raise UserError(f"Giá trị không hợp lệ: {key}={d[key]}")
        if d.get("status", "todo") not in STATUS:
            raise UserError("Trạng thái không hợp lệ")

    def list_frames(self) -> list[dict]:
        with self.db() as c:
            rows = [dict(r) for r in c.execute(
                "SELECT f.id,f.video_id,f.t,f.width,f.height,f.status,f.weather,f.timeofday,f.boxes,f.touched,"
                "f.prelabel,f.nclasses,f.name,v.split FROM frames f JOIN videos v ON v.id=f.video_id ORDER BY v.created,f.t")]
        for r in rows:
            r["boxes"] = json.loads(r["boxes"])
        return rows

    def update_frames(self, ids: list[str], d: dict) -> None:
        self._check_tags(d)
        with self.db() as c:
            for fid in ids:
                r = c.execute("SELECT * FROM frames WHERE id=?", (fid,)).fetchone()
                if not r:
                    raise UserError(f"Không tìm thấy ảnh {fid}")
                sets = {k: d[k] for k in ("status", "weather", "timeofday") if k in d}
                if "boxes" in d:
                    sets.update(boxes=json.dumps(clean_boxes(d["boxes"], r["width"], r["height"])), touched=1)
                if d.get("status") == "done":
                    sets.update(nclasses=len(CLASSES), touched=1)   # approved boxes count as a person's boxes
                if not sets:
                    raise UserError("Không có gì để lưu")
                sets["updated"] = time.time()
                c.execute(f"UPDATE frames SET {','.join(k + '=?' for k in sets)} WHERE id=?", (*sets.values(), fid))

    def purge_rejected(self) -> int:
        with self.db() as c:
            rows = c.execute("SELECT id,video_id FROM frames WHERE status='rejected'").fetchall()
            c.execute("DELETE FROM frames WHERE status='rejected'")
        for r in rows:
            self.image(r).unlink(missing_ok=True)
            self.thumb(r).unlink(missing_ok=True)
        return len(rows)

    # -------------------------------------------------------------- models
    def list_models(self) -> list[dict]:
        with self.db() as c:
            rows = [dict(r) for r in c.execute("SELECT * FROM models ORDER BY added")]
            used: dict[str, int] = {}
            for tag, n in c.execute("SELECT prelabel, COUNT(*) FROM frames GROUP BY prelabel"):
                for name in tag.split(" + "):
                    used[name] = used.get(name, 0) + n
        out = []
        for r in rows:
            p = self.root / "models" / r["name"]
            if p.is_file():
                out.append({"name": r["name"], "classes": json.loads(r["classes"]), "mapping": json.loads(r["mapping"]),
                            "bytes": p.stat().st_size, "used": used.get(r["name"], 0)})
        return out

    def add_model(self, job: "Job", path: str) -> str:
        """Copy a .pt into models/, read its class names and guess the mapping to our classes."""
        src = Path(path.strip().strip("'\"")).expanduser()
        if src.suffix.lower() != ".pt" or not src.is_file():
            raise UserError(f"Không phải file model .pt: {src}")
        dst = self.root / "models" / src.name
        copied = src.resolve() != dst.resolve()
        if copied:
            if dst.exists():
                raise UserError(f"Đã có model tên {src.name}. Đổi tên file mới hoặc xoá model cũ")
            shutil.copyfile(src, dst)
        try:
            classes = {str(int(i)): str(n) for i, n in load_yolo(dst).names.items()}
        except Exception as e:  # noqa: BLE001 - any broken or foreign file ends here
            dst.unlink(missing_ok=True)
            if isinstance(e, UserError):
                raise
            traceback.print_exc()
            raise UserError(f"Không đọc được model {src.name}: {type(e).__name__}: {str(e)[:200]}") from None
        mapping = guess_mapping(classes)
        with self.db() as c:
            c.execute("INSERT OR REPLACE INTO models VALUES(?,?,?,?)", (dst.name, json.dumps(classes), json.dumps(mapping), time.time()))
        return f"Đã thêm model {dst.name}" + ("" if mapping else ". Hãy ghép lớp của model với nhãn của app")

    def download_model(self, job: "Job", name: str) -> str:
        if name not in SAMPLE_MODELS:
            raise UserError("Không có model mẫu này")
        dst = self.root / "models" / name
        if dst.exists():
            raise UserError("Model này đã có")
        import ssl
        import urllib.request
        try:
            import certifi                      # a packaged app has no system certificate path
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()
        tmp = dst.with_name(name + ".part")
        try:
            with urllib.request.urlopen(SAMPLE_URL + name, timeout=60, context=ctx) as r, open(tmp, "wb") as fh:
                job.total = int(r.headers.get("Content-Length") or 0) >> 20
                while chunk := r.read(1 << 18):
                    if job.cancelled:
                        return "Đã dừng tải"
                    fh.write(chunk)
                    job.done = fh.tell() >> 20
            tmp.rename(dst)
        except OSError as e:
            raise UserError(f"Không tải được model: {e}") from None
        finally:
            tmp.unlink(missing_ok=True)
        return self.add_model(job, str(dst))

    def set_mapping(self, name: str, mapping: dict) -> None:
        clean = {str(int(k)): int(v) for k, v in mapping.items()}
        if any(v not in range(len(CLASSES)) for v in clean.values()):
            raise UserError("Lớp không hợp lệ")
        with self.db() as c:
            if not c.execute("UPDATE models SET mapping=? WHERE name=?", (json.dumps(clean), name)).rowcount:
                raise UserError("Không tìm thấy model")

    def delete_model(self, name: str) -> None:
        with self.db() as c:
            if not c.execute("DELETE FROM models WHERE name=?", (name,)).rowcount:
                raise UserError("Không tìm thấy model")
        (self.root / "models" / name).unlink(missing_ok=True)

    def prelabel(self, job: "Job", name: str, conf: float = 0.25, imgsz: int = 960, device: str | None = None,
                 ids: list[str] | None = None) -> str:
        """Draw first boxes on frames whose photo was kept. A person's boxes are never changed.

        Untouched frame: boxes of the classes this model knows are replaced, others stay, so two models can be combined.
        Frame edited when the app had fewer classes: only boxes of the newer classes are added, once.
        """
        info = next((m for m in self.list_models() if m["name"] == name), None)
        if not info:
            raise UserError("Hãy chọn một model")
        mapping = {int(k): v for k, v in info["mapping"].items()}
        if not mapping:
            raise UserError("Model này chưa ghép lớp. Vào bước 3 để ghép với nhãn của app")
        with self.db() as c:
            rows = [r for r in c.execute("SELECT * FROM frames WHERE status='todo'") if self.merge(r, [], mapping, name)]
        if ids is not None:
            wanted = set(ids)
            rows = [r for r in rows if r["id"] in wanted]
        if not rows:
            raise UserError("Không có ảnh nào để chạy. Model chỉ chạy trên ảnh đã giữ ở bước 2, và không đụng tới box người đã sửa")
        model = load_yolo(self.root / "models" / name)
        job.total, n = len(rows), 0
        for r in rows:
            if job.cancelled:
                break
            res = model.predict(str(self.image(r)), conf=conf, imgsz=imgsz, classes=list(mapping), device=device, verbose=False,
                                save=False)[0]
            boxes = [dict(zip(("x1", "y1", "x2", "y2"), xy), cls=mapping[int(k)], score=s, src="model")
                     for xy, k, s in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist())]
            boxes = clean_boxes(boxes, r["width"], r["height"])
            with self.db() as c:       # read again: the person may have edited it meanwhile
                c.execute("BEGIN IMMEDIATE")
                now = c.execute("SELECT * FROM frames WHERE id=? AND status='todo'", (r["id"],)).fetchone()
                new = now and self.merge(now, boxes, mapping, name)
                if new:
                    c.execute("UPDATE frames SET boxes=?, prelabel=? WHERE id=?", (json.dumps(new[0]), new[1], r["id"]))
                    n += 1
            job.done += 1
        return f"Đã vẽ box sẵn cho {n} ảnh bằng {name}"

    @staticmethod
    def merge(f, boxes: list[dict], mapping: dict, name: str) -> tuple[list[dict], str] | None:
        """(boxes, model names) after this model ran on frame ``f``; None when it must not touch the frame."""
        old, known = json.loads(f["boxes"]), set(mapping.values())
        if f["touched"] and (old or f["prelabel"]):      # without boxes or a model run there is nothing of theirs to protect
            known = {k for k in known if k >= f["nclasses"]}
            if not known or any(b["cls"] >= f["nclasses"] for b in old):
                return None
        kept = [b for b in old if b["cls"] not in known]
        names = [n for n in f["prelabel"].split(" + ") if n and n != name] if kept else []
        return kept + [b for b in boxes if b["cls"] in known], " + ".join([*names, name])

    # -------------------------------------------------------------- data of the first version
    def old_data(self) -> bool:
        old = OLD_WORKSPACE.expanduser()
        if not (old / "labels.db").is_file() or old.resolve() == self.root:
            return False
        with self.db() as c:
            return not c.execute("SELECT 1 FROM videos LIMIT 1").fetchone()

    def import_old(self, job: "Job") -> str:
        """Move files (instant on one disk) and copy the database; the old labels.db stays as a spare."""
        if not self.old_data():
            raise UserError("Không có dữ liệu cũ để chuyển, hoặc app đã có video")
        old = OLD_WORKSPACE.expanduser()
        for name, new in (("videos", "videos"), ("frames", "frames"), ("thumbs", "thumbs"), ("exports", "results")):
            for item in list((old / name).iterdir()) if (old / name).is_dir() else []:
                if not (self.root / new / item.name).exists():
                    shutil.move(str(item), str(self.root / new / item.name))
        src = sqlite3.connect(old / "labels.db")
        dst = sqlite3.connect(self.db_path)
        src.backup(dst)
        src.close()
        dst.executescript(SCHEMA)
        self.migrate(dst)
        dst.commit()
        dst.close()
        return "Đã chuyển dữ liệu cũ vào app"

    # -------------------------------------------------------------- results
    def result_dir(self, name: str) -> Path:
        p = self.root / "results" / name
        if not re.fullmatch(r"[0-9-]+", name) or not (p / "manifest.jsonl").is_file():
            raise UserError("Không tìm thấy kết quả này")
        return p

    def list_results(self) -> list[dict]:
        out = []
        for p in sorted((self.root / "results").iterdir(), reverse=True):
            if re.fullmatch(r"[0-9-]+", p.name) and (p / "manifest.jsonl").is_file():
                with open(p / "manifest.jsonl", encoding="utf-8") as fh:
                    out.append({"name": p.name, "images": sum(1 for _ in fh), "path": str(p)})
        return out

    def read_result(self, name: str) -> list[dict]:
        keys = ("sample_id", "image_path", "width", "height", "split", "weather", "timeofday", "boxes", "labels",
                "difficult", "ignore_boxes")
        with open(self.result_dir(name) / "manifest.jsonl", encoding="utf-8") as fh:
            return [{k: r.get(k) for k in keys} for r in map(json.loads, fh)]

    # -------------------------------------------------------------- export
    def export(self, job: "Job", ignore: str = "mask") -> str:
        """Finished frames only -> YOLO folder + manifest.jsonl (data-v6 field names) + sources.csv."""
        if ignore not in ("mask", "drop", "keep"):
            raise UserError("Cách xử lý vùng bỏ qua không hợp lệ")
        videos = {v["id"]: v for v in self.list_videos()}
        frames = [f for f in self.list_frames() if f["status"] == "done"]
        ready = [f for f in frames if f["split"] and f["weather"]]
        skipped = len(frames) - len(ready)
        if not ready:
            raise UserError("Chưa có ảnh nào vừa duyệt xong, vừa có thời tiết và video đã chọn tập train/val/test")
        out = self.root / "results" / time.strftime("%Y%m%d-%H%M%S")
        part = out.with_name(out.name + ".part")
        part.mkdir(parents=True)
        job.total, dropped, rows = len(ready), 0, []
        for f in ready:
            if job.cancelled:
                shutil.rmtree(part)
                return "Đã dừng xuất, không giữ file dở"
            job.done += 1
            split, w, h = f["split"], f["width"], f["height"]
            ign = [b for b in f["boxes"] if b["cls"] == IGNORE]
            boxes = [b for b in f["boxes"] if b["cls"] != IGNORE]
            if ign and ignore == "drop":
                dropped += 1
                continue
            img, lab = part / "images" / split / f"{f['id']}.jpg", part / "labels" / split / f"{f['id']}.txt"
            img.parent.mkdir(parents=True, exist_ok=True)
            lab.parent.mkdir(parents=True, exist_ok=True)
            if ign and ignore == "mask":
                self._mask(self.image(f), img, ign, boxes, w, h)
            else:
                try:
                    os.link(self.image(f), img)      # no extra disk space
                except OSError:
                    shutil.copyfile(self.image(f), img)
            lab.write_text("".join(
                f"{b['cls']} {(b['x1'] + b['x2']) / 2 / w:.6f} {(b['y1'] + b['y2']) / 2 / h:.6f} "
                f"{(b['x2'] - b['x1']) / w:.6f} {(b['y2'] - b['y1']) / h:.6f}\n" for b in boxes), "utf-8")
            v, wp = videos[f["video_id"]], WEATHER[f["weather"]]
            xyxy = lambda b: [b["x1"], b["y1"], b["x2"], b["y2"]]  # noqa: E731
            rows.append({
                "sample_id": f["id"], "image_id": f["id"], "asset_id": f["id"], "source_id": f["id"],
                "source_image_id": f["id"], "parent_source_id": None, "source_video": f"selfvideo:{v['id']}",
                "source_dataset": "selfvideo", "original_split": split, "split": split,
                "image_path": img.relative_to(part).as_posix(), "label_path": lab.relative_to(part).as_posix(),
                "asset_type": "original", "synthetic_method": None, "is_synthetic": False, "width": w, "height": h,
                "weather": f["weather"], "weather_original": f["weather"], "weather_protocol": wp,
                "weather_multihot": MULTIHOT[wp],
                "timeofday": f["timeofday"] or "undefined", "scene": "undefined",
                "boxes": [xyxy(b) for b in boxes], "labels": [b["cls"] for b in boxes],
                "difficult": [b["difficult"] for b in boxes], "ignore_boxes": [xyxy(b) for b in ign],
                "ignore_mode": ignore, "eval_class_ids": None, "group": f"selfvideo:{v['channel'] or v['id']}",
                "pool": f["weather"], "class_map_version": CLASS_MAP, "reviewed_classes": f["nclasses"],
                "provenance": {"url": v["url"], "channel": v["channel"], "license": v["license"], "time_s": None if f["name"] else f["t"], "file": f["name"] or None,
                               "prelabel_model": f["prelabel"] or None}})
        if not rows:
            shutil.rmtree(part)
            raise UserError("Mọi ảnh đã duyệt đều có vùng bỏ qua nên không còn ảnh nào để xuất")
        with open(part / "manifest.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        used = [s for s in SPLITS if any(r["split"] == s for r in rows)]
        (part / "data.yaml").write_text("".join(f"{s}: images/{s}\n" for s in used) +
                                        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)), "utf-8")
        with open(part / "sources.csv", "w", encoding="utf-8-sig", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["video_id", "title", "channel", "url", "license", "split", "images", "notes"])
            for vid, v in videos.items():
                n = sum(r["source_video"] == f"selfvideo:{vid}" for r in rows)
                if n:
                    wr.writerow([vid, v["title"], v["channel"], v["url"], v["license"], v["split"], n, v["notes"]])
        part.rename(out)
        msg = f"Đã xuất {len(rows)} ảnh vào {out}"
        if skipped:
            msg += f". Bỏ qua {skipped} ảnh đã duyệt vì thiếu thời tiết hoặc chưa chọn tập"
        old = sum(r["reviewed_classes"] < len(CLASSES) for r in rows)
        if old:
            msg += f". Chú ý: {old} ảnh duyệt từ trước khi có nhãn đèn và biển báo"
        if dropped:
            msg += f". Loại {dropped} ảnh có vùng bỏ qua"
        return msg

    @staticmethod
    def _mask(src: Path, dst: Path, ign: list[dict], boxes: list[dict], w: int, h: int) -> None:
        """Grey (114, the letterbox colour) over ignore regions, then paste labelled vehicles back on top.
        All in RGB: YUV overlays mix full and limited range and would shift the brightness of the pasted vehicles."""
        chain, last = "[0:v]format=gbrp,split=%d[b0]" % (len(boxes) + 1), "b0"
        chain += "".join(f"[s{i}]" for i in range(len(boxes)))
        fills = ",".join(f"drawbox=x={int(b['x1'])}:y={int(b['y1'])}:w={max(1, round(b['x2'] - b['x1']))}:"
                         f"h={max(1, round(b['y2'] - b['y1']))}:color=0x727272:t=fill" for b in ign)
        chain += f";[{last}]{fills}[m]"
        last = "m"
        for i, b in enumerate(boxes):
            x, y = int(b["x1"]), int(b["y1"])
            cw, ch = min(w - x, max(2, round(b["x2"]) - x)), min(h - y, max(2, round(b["y2"]) - y))
            chain += f";[s{i}]crop={cw}:{ch}:{x}:{y}:exact=1[c{i}];[{last}][c{i}]overlay={x}:{y}:format=gbrp[o{i}]"
            last = f"o{i}"
        p = run_ffmpeg(["-y", "-loglevel", "error", "-i", str(src), "-filter_complex", chain, "-map", f"[{last}]",
                        "-frames:v", "1", "-q:v", "2", "-pix_fmt", "yuvj420p", str(dst)])
        if p.returncode or not dst.exists():
            raise UserError("ffmpeg không che được vùng bỏ qua: " + p.stderr.decode("utf-8", "replace")[-300:])


# ------------------------------------------------------------------ one background job at a time
class Job:
    def __init__(self, kind: str = ""):
        self.kind, self.done, self.total = kind, 0, 0
        self.running, self.cancelled, self.message, self.error = False, False, "", ""


class Jobs:
    def __init__(self):
        self.lock, self.job = threading.Lock(), Job()

    def start(self, kind: str, fn, *args) -> None:
        with self.lock:
            if self.job.running:
                raise UserError("Đang có việc khác chạy, đợi xong hoặc bấm Dừng")
            job = self.job = Job(kind)
            job.running = True

        def work():
            try:
                job.message = fn(job, *args)
            except UserError as e:
                job.error = str(e)
            except Exception as e:  # noqa: BLE001 - shown in the UI, traceback in the terminal
                traceback.print_exc()
                job.error = f"{type(e).__name__}: {e}"
            finally:
                job.running = False

        threading.Thread(target=work, daemon=True).start()


# ------------------------------------------------------------------ HTTP
class Handler(BaseHTTPRequestHandler):
    ws: Workspace
    jobs: Jobs
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def reply(self, body, code: int = 200, ctype: str = "application/json; charset=utf-8") -> None:
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path, ctype: str) -> None:
        if not path.is_file():
            return self.reply({"error": "Không thấy file"}, 404)
        size = path.stat().st_size
        a, b, code = 0, size - 1, 200
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m and (m[1] or m[2]):
            if m[1]:
                a, b = int(m[1]), min(int(m[2]) if m[2] else b, b)
            else:
                a = max(0, size - int(m[2]))
            if a > b:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                return self.end_headers()
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.end_headers()
        with open(path, "rb") as fh:
            fh.seek(a)
            left = b - a + 1
            while left > 0:
                chunk = fh.read(min(1 << 18, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def handle_any(self):
        try:
            # Only this machine's own page may talk to us (blocks other web sites and DNS rebinding).
            if self.headers.get("Host", "").rsplit(":", 1)[0] not in ("127.0.0.1", "localhost"):
                return self.reply({"error": "host"}, 403)
            if self.command != "GET" and self.headers.get("X-Labeler") != "1":
                self.close_connection = True
                return self.reply({"error": "origin"}, 403)
            url = urlparse(self.path)
            parts = [unquote(p) for p in url.path.strip("/").split("/")]
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            self.route(self.command, parts, q)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except (UserError, KeyError, TypeError, ValueError) as e:
            if not isinstance(e, UserError):
                traceback.print_exc()
            self.close_connection = True
            self.reply({"error": str(e) or type(e).__name__}, 400)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.close_connection = True
            self.reply({"error": f"{type(e).__name__}: {e}"}, 500)

    do_GET = do_POST = do_PUT = do_DELETE = handle_any

    def json(self) -> dict:
        return json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")

    def upload(self, name: str, folder: str, allowed: set[str]) -> Path:
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).lstrip(".")
        if Path(name).suffix.lower() not in allowed:
            raise UserError("Chỉ nhận file " + ", ".join(sorted(allowed)))
        dst = self.ws.root / folder / name
        if dst.exists():
            raise UserError(f"Đã có file tên {name} trong app")
        left = int(self.headers["Content-Length"])
        if left > shutil.disk_usage(self.ws.root).free - (1 << 28):
            raise UserError("Ổ đĩa không đủ chỗ để sao chép file này")
        tmp = dst.with_name(dst.name + ".part")
        try:
            with open(tmp, "wb") as fh:
                while left:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        raise UserError("Tải file bị ngắt giữa chừng")
                    fh.write(chunk)
                    left -= len(chunk)
            tmp.rename(dst)
        finally:
            tmp.unlink(missing_ok=True)
        return dst

    def route(self, method: str, p: list[str], q: dict) -> None:
        ws, ok = self.ws, {"ok": True}
        if method == "GET":
            if p == [""]:
                return self.reply((HERE / "index.html").read_bytes(), ctype="text/html; charset=utf-8")
            if p == ["api", "state"]:
                return self.reply({"videos": ws.list_videos(), "frames": ws.list_frames(), "workspace": str(ws.root),
                                   "version": VERSION, "nclasses": len(CLASSES), "models": ws.list_models(), "samples": SAMPLE_MODELS, "old_data": ws.old_data(),
                                   "free": shutil.disk_usage(ws.root).free})
            if p == ["api", "results"]:
                return self.reply(ws.list_results())
            if p[:2] == ["api", "results"] and len(p) == 3:
                return self.reply(ws.read_result(p[2]))
            if p[0] == "result" and len(p) == 5 and p[2] == "images" and p[3] in SPLITS and re.fullmatch(r"[\w-]+\.jpg", p[4]):
                return self.send_file(ws.result_dir(p[1]).joinpath(*p[2:]), "image/jpeg")
            if p == ["api", "job"]:
                return self.reply(vars(self.jobs.job))
            if p[0] == "video" and len(p) == 2:
                f = ws.video_file(ws.video(p[1]))
                return self.send_file(f, {".webm": "video/webm", ".mkv": "video/x-matroska"}.get(f.suffix.lower(), "video/mp4"))
            if p[0] == "still" and len(p) == 2:
                src = ws.video_file(ws.video(p[1]))
                r = run_ffmpeg(["-loglevel", "error", "-ss", f"{max(0.0, float(q.get('t', 0))):.3f}", "-i", str(src),
                                "-frames:v", "1", "-vf", "scale=960:-2", "-q:v", "4", "-f", "mjpeg", "pipe:1"])
                return self.reply(r.stdout, ctype="image/jpeg") if r.stdout else self.reply({"error": "Hết video"}, 404)
            if p[0] in ("image", "thumb") and len(p) == 2:
                with ws.db() as c:
                    f = c.execute("SELECT id,video_id FROM frames WHERE id=?", (p[1],)).fetchone()
                if f:
                    return self.send_file(ws.image(f) if p[0] == "image" else ws.thumb(f), "image/jpeg")
        elif p[0] == "api":
            if method == "PUT" and p == ["api", "upload"]:
                dst = self.upload(q["name"], "videos", VIDEO_EXT)
                try:
                    return self.reply({"id": ws.add_video(str(dst))})
                except UserError:
                    dst.unlink()
                    raise
            if method == "PUT" and p == ["api", "upload-image"]:
                name = re.split(r"[/\\]", q["name"])[-1]
                tmp = self.upload(f"{uuid.uuid4().hex}{Path(name).suffix}", "incoming", IMAGE_EXT)
                try:
                    return self.reply(ws.add_image(tmp, name, q.get("source", "")))
                finally:
                    tmp.unlink(missing_ok=True)
            if method == "PUT" and p == ["api", "upload-model"]:
                if self.jobs.job.running:
                    self.close_connection = True
                    raise UserError("Đang có việc khác chạy, đợi xong rồi thêm model")
                self.jobs.start("model", ws.add_model, str(self.upload(q["name"], "models", {".pt"})))
                return self.reply(ok)
            d = self.json()
            if method == "POST" and p == ["api", "images"]:
                src = Path(d["path"])
                return self.reply(ws.add_image(src, src.name, d.get("source", "")))
            if method == "POST" and p == ["api", "videos"]:
                return self.reply({"id": ws.add_video(d["path"])})
            if method == "POST" and p[1] == "videos" and len(p) == 3:
                ws.update_video(p[2], d)
                return self.reply(ok)
            if method == "POST" and p[1] == "marks" and len(p) == 3:
                ws.set_marks(p[2], d["marks"])
                return self.reply(ok)
            if method == "DELETE" and p[1] == "videos" and len(p) == 3:
                if self.jobs.job.running:
                    raise UserError("Đang có việc khác chạy, đợi xong rồi xoá")
                ws.delete_video(p[2], bool(d.get("keep_frames")))
                return self.reply(ok)
            if method == "POST" and p == ["api", "cut"]:
                if "every" in d:
                    self.jobs.start("cut", ws.cut_every, d["video"], d["every"], d.get("tags", {}), d.get("start", 0), d.get("end"))
                else:
                    self.jobs.start("cut", ws.cut_marks, d["video"])
                return self.reply(ok)
            if method == "POST" and p == ["api", "frames"]:
                ws.update_frames(d["ids"], d["set"])
                return self.reply(ok)
            if method == "POST" and p == ["api", "purge"]:
                return self.reply({"n": ws.purge_rejected()})
            if method == "POST" and p == ["api", "models"]:
                if "sample" in d:
                    self.jobs.start("download", ws.download_model, d["sample"])
                else:
                    self.jobs.start("model", ws.add_model, d["path"])
                return self.reply(ok)
            if p[1] == "models" and len(p) == 3 and method in ("POST", "DELETE"):
                if self.jobs.job.running:
                    raise UserError("Đang có việc khác chạy, đợi xong rồi sửa model")
                if method == "POST":
                    ws.set_mapping(p[2], d["mapping"])
                else:
                    ws.delete_model(p[2])
                return self.reply(ok)
            if method == "POST" and p == ["api", "prelabel"]:
                self.jobs.start("prelabel", ws.prelabel, d["model"], float(d.get("conf", 0.25)), int(d.get("imgsz", 960)), None, d.get("ids"))
                return self.reply(ok)
            if method == "POST" and p == ["api", "import-old"]:
                self.jobs.start("import", ws.import_old)
                return self.reply(ok)
            if method == "DELETE" and p[1] == "results" and len(p) == 3:
                shutil.rmtree(ws.result_dir(p[2]))
                return self.reply(ok)
            if method == "POST" and p == ["api", "open"]:
                open_folder(ws.result_dir(d["result"]) if "result" in d else ws.root / {"models": "models", "results": "results"}.get(d.get("what"), "."))
                return self.reply(ok)
            if method == "POST" and p == ["api", "export"]:
                self.jobs.start("export", ws.export, d.get("ignore", "mask"))
                return self.reply(ok)
            if method == "POST" and p == ["api", "cancel"]:
                self.jobs.job.cancelled = True
                return self.reply(ok)
        self.reply({"error": "Không có địa chỉ này"}, 404)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"      # on Windows that flag would let two copies share the port

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):     # browsers drop video connections all the time
            super().handle_error(request, client_address)


def make_server(ws: Workspace, port: int) -> ThreadingHTTPServer:
    handler = type("H", (Handler,), {"ws": ws, "jobs": Jobs()})
    return Server(("127.0.0.1", port), handler)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", choices=["serve", "prelabel"], default="serve")
    ap.add_argument("--workspace", type=Path, default=HERE / DATA_DIR)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--weights", help="prelabel: .pt file (copied into the models folder)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device")
    a = ap.parse_args(argv)
    try:
        ffmpeg_exe()
        ws = Workspace(a.workspace)
        if a.command == "prelabel":
            if not a.weights:
                raise UserError("Thiếu --weights")
            w = Path(a.weights)
            if not (ws.root / "models" / w.name).exists():
                print(ws.add_model(Job(), a.weights))
            print(ws.prelabel(Job(), w.name, a.conf, a.imgsz, a.device))
            return 0
    except UserError as e:
        print(e, file=sys.stderr)
        return 1
    srv = make_server(ws, a.port)
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    print(f"Mở {url}\nDữ liệu nằm ở {ws.root}\nBấm Ctrl+C để tắt.")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
