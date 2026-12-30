#!/usr/bin/env python3
"""Local tool to cut weather videos into frames, review / manage them, fix the boxes and export YOLO labels.

    python labeler.py [--workspace ~/weather-labels] [--port 8765]                 # web UI on 127.0.0.1
    python labeler.py prelabel --workspace ~/weather-labels --weights best.pt      # draw first boxes (e.g. on a GPU)

Needs Python >= 3.9 and ffmpeg (on PATH, or ``pip install imageio-ffmpeg``). ``ultralytics`` only for pre-labelling.
Workspace: ``labels.db`` (all labels), ``videos/``, ``frames/``, ``thumbs/``, ``exports/``, ``backups/``.
"""
from __future__ import annotations

import argparse
import csv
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
import webbrowser
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

HERE = Path(__file__).resolve().parent
CLASSES = ["Car", "LargeVehicle"]          # car2-v1, same ids as data-v6
IGNORE = -1                                # region where vehicles cannot be told apart
WEATHER = {"clear": "benign", "rain": "rain", "fog": "fog", "snow": "snow"}   # pool -> weather_protocol
MULTIHOT = {"benign": [1, 0, 0, 0], "rain": [0, 1, 0, 0], "fog": [0, 0, 1, 0], "snow": [0, 0, 0, 1]}
SEVERITY = ["light", "medium", "heavy"]
TIMEOFDAY = ["daytime", "night", "dawn/dusk"]
SPLITS = ["train", "val", "test"]
STATUS = ["todo", "done", "rejected"]
VIDEO_EXT = {".mp4", ".webm", ".mkv", ".mov", ".m4v", ".avi"}
MIN_BOX = 2.0                              # px, same rule as data-v6
COCO_TO_CLASS = {"car": 0, "truck": 1, "bus": 1}

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos(
  id TEXT PRIMARY KEY, path TEXT NOT NULL, title TEXT DEFAULT '', channel TEXT DEFAULT '', url TEXT DEFAULT '',
  license TEXT DEFAULT '', notes TEXT DEFAULT '', split TEXT DEFAULT '', duration REAL DEFAULT 0, created REAL);
CREATE TABLE IF NOT EXISTS frames(
  id TEXT PRIMARY KEY, video_id TEXT NOT NULL REFERENCES videos(id), t REAL NOT NULL, width INT, height INT,
  status TEXT DEFAULT 'todo', weather TEXT DEFAULT '', severity TEXT DEFAULT '', timeofday TEXT DEFAULT '',
  boxes TEXT DEFAULT '[]', touched INT DEFAULT 0, prelabel TEXT DEFAULT '', updated REAL);
CREATE INDEX IF NOT EXISTS frames_video ON frames(video_id, t);
CREATE TABLE IF NOT EXISTS marks(video_id TEXT NOT NULL, ms INT NOT NULL, PRIMARY KEY(video_id, ms));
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
    return subprocess.run([ffmpeg_exe(), "-hide_banner", "-nostdin", *args], capture_output=True)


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


def sample_times(every: float, duration: float) -> list[float]:
    """0, every, 2 * every ... up to the end of the video."""
    every = float(every)
    if not every >= 0.1:
        raise UserError("Khoảng cách giữa hai ảnh phải từ 0,1 giây")
    if not duration > 0:
        raise UserError("Không đọc được độ dài video, hãy tự đánh dấu chỗ cắt")
    return [round(i * every, 3) for i in range(int(duration / every + 1e-6) + 1) if i * every < duration]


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


# ------------------------------------------------------------------ workspace
class Workspace:
    def __init__(self, root: Path):
        self.root = root.expanduser().resolve()
        for d in ("videos", "frames", "thumbs", "exports", "backups"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "labels.db"
        if self.db_path.exists():
            self.backup()
        with self.db() as c:
            c.executescript(SCHEMA)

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
        stored = str(p.relative_to(self.root)) if self.root in p.parents else str(p)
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
            r["in_workspace"] = not p.is_absolute()
            p = p if p.is_absolute() else self.root / p
            r["exists"] = p.is_file()
            r["bytes"] = p.stat().st_size if r["exists"] else 0
        return rows

    def delete_video(self, vid: str, keep_frames: bool) -> None:
        """Only files inside the workspace are removed; a video added by path stays where it is."""
        v = self.video(vid)
        if not Path(v["path"]).is_absolute():
            (self.root / v["path"]).unlink(missing_ok=True)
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
    def cut_every(self, job: "Job", vid: str, every: float, tags: dict) -> str:
        """Automatic: one frame every ``every`` seconds from the start of the video."""
        return self._cut(job, vid, sample_times(every, self.video(vid)["duration"]), tags)

    def cut_marks(self, job: "Job", vid: str, tags: dict) -> str:
        """Manual: only the points the person marked."""
        times = [ms / 1000 for ms in self.marks(vid)]
        if not times:
            raise UserError("Chưa đánh dấu chỗ cắt nào")
        msg = self._cut(job, vid, times, tags)
        if not job.cancelled:
            with self.db() as c:
                c.execute("DELETE FROM marks WHERE video_id=?", (vid,))
        return msg

    def marks(self, vid: str) -> list[int]:
        with self.db() as c:
            return [r[0] for r in c.execute("SELECT ms FROM marks WHERE video_id=? ORDER BY ms", (vid,))]

    def set_marks(self, vid: str, ms: list) -> None:
        self.video(vid)
        with self.db() as c:
            c.execute("DELETE FROM marks WHERE video_id=?", (vid,))
            c.executemany("INSERT INTO marks VALUES(?,?)", [(vid, m) for m in {max(0, int(x)) for x in ms}])

    def _cut(self, job: "Job", vid: str, times: list[float], tags: dict) -> str:
        src = self.video_file(self.video(vid))
        self._check_tags(tags)
        job.total = len(times)
        for d in ("frames", "thumbs"):
            (self.root / d / vid).mkdir(parents=True, exist_ok=True)
        with self.db() as c:
            have = {r[0] for r in c.execute("SELECT id FROM frames WHERE video_id=?", (vid,))}
        added = old = failed = 0
        for t in times:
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
                    c.execute("INSERT INTO frames(id,video_id,t,width,height,weather,severity,timeofday,updated) VALUES(?,?,?,?,?,?,?,?,?)",
                              (f["id"], vid, t, w, h, tags.get("weather", ""), tags.get("severity", ""), tags.get("timeofday", ""), time.time()))
                added += 1
            job.done += 1
        msg = f"Đã thêm {added} ảnh"
        if old:
            msg += f", {old} ảnh đã có từ trước"
        if failed:
            msg += f", {failed} vị trí không đọc được"
        return msg

    @staticmethod
    def _check_tags(d: dict) -> None:
        for key, allowed in (("weather", WEATHER), ("severity", SEVERITY), ("timeofday", TIMEOFDAY)):
            if d.get(key, "") not in ("", *allowed):
                raise UserError(f"Giá trị không hợp lệ: {key}={d[key]}")
        if d.get("status", "todo") not in STATUS:
            raise UserError("Trạng thái không hợp lệ")

    def list_frames(self) -> list[dict]:
        with self.db() as c:
            rows = [dict(r) for r in c.execute(
                "SELECT f.id,f.video_id,f.t,f.width,f.height,f.status,f.weather,f.severity,f.timeofday,f.boxes,f.touched,"
                "f.prelabel,v.split FROM frames f JOIN videos v ON v.id=f.video_id ORDER BY v.created,f.t")]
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
                sets = {k: d[k] for k in ("status", "weather", "severity", "timeofday") if k in d}
                if "boxes" in d:
                    sets.update(boxes=json.dumps(clean_boxes(d["boxes"], r["width"], r["height"])), touched=1)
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

    # -------------------------------------------------------------- pre-labelling
    def prelabel(self, job: "Job", weights: str, conf: float = 0.25, imgsz: int = 960, device: str | None = None) -> str:
        """Fill frames nobody has edited yet; a frame a person touched or finished is never overwritten."""
        try:
            from ultralytics import YOLO
        except ImportError:
            raise UserError("Muốn vẽ box sẵn thì cần cài thêm: pip install ultralytics") from None
        model = YOLO(str(Path(weights).expanduser()) if os.sep in weights or "~" in weights else weights)
        names = model.names
        if set(CLASSES) <= set(names.values()):
            mapping = {i: CLASSES.index(n) for i, n in names.items() if n in CLASSES}
        else:
            mapping = {i: COCO_TO_CLASS[n] for i, n in names.items() if n in COCO_TO_CLASS}
        if not mapping:
            raise UserError(f"Model không có lớp xe nào dùng được: {list(names.values())[:10]}")
        with self.db() as c:
            rows = c.execute("SELECT id,video_id,width,height FROM frames WHERE status='todo' AND touched=0").fetchall()
        job.total, n = len(rows), 0
        tag = Path(weights).name
        for r in rows:
            if job.cancelled:
                break
            res = model.predict(str(self.image(r)), conf=conf, imgsz=imgsz, classes=list(mapping), device=device, verbose=False)[0]
            boxes = [dict(zip(("x1", "y1", "x2", "y2"), xy), cls=mapping[int(k)], score=s, src="model")
                     for xy, k, s in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist())]
            boxes = clean_boxes(boxes, r["width"], r["height"])
            with self.db() as c:       # re-check: the person may have edited it meanwhile
                n += c.execute("UPDATE frames SET boxes=?, prelabel=? WHERE id=? AND status='todo' AND touched=0",
                               (json.dumps(boxes), tag, r["id"])).rowcount
            job.done += 1
        return f"Đã vẽ box sẵn cho {n} ảnh bằng {tag}"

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
        out = self.root / "exports" / time.strftime("%Y%m%d-%H%M%S")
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
                "weather_multihot": MULTIHOT[wp], "weather_severity": f["severity"] or None,
                "timeofday": f["timeofday"] or "undefined", "scene": "undefined",
                "boxes": [xyxy(b) for b in boxes], "labels": [b["cls"] for b in boxes],
                "difficult": [b["difficult"] for b in boxes], "ignore_boxes": [xyxy(b) for b in ign],
                "ignore_mode": ignore, "eval_class_ids": None, "group": f"selfvideo:{v['channel'] or v['id']}",
                "pool": f["weather"], "class_map_version": "car2-v1",
                "provenance": {"url": v["url"], "channel": v["channel"], "license": v["license"], "time_s": f["t"],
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

    def upload(self, name: str) -> str:
        name = re.sub(r"[/\\\0:]", "_", name).lstrip(".")
        if Path(name).suffix.lower() not in VIDEO_EXT:
            raise UserError("Chỉ nhận file " + ", ".join(sorted(VIDEO_EXT)))
        dst = self.ws.root / "videos" / name
        if dst.exists():
            raise UserError("File cùng tên đã có trong thư mục videos")
        left = int(self.headers["Content-Length"])
        if left > shutil.disk_usage(self.ws.root).free - (1 << 28):
            raise UserError("Ổ đĩa không đủ chỗ. Hãy dán đường dẫn file để dùng tại chỗ, không cần sao chép")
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
        try:
            return self.ws.add_video(str(dst))
        except UserError:
            dst.unlink()
            raise

    def route(self, method: str, p: list[str], q: dict) -> None:
        ws, ok = self.ws, {"ok": True}
        if method == "GET":
            if p == [""]:
                return self.reply((HERE / "index.html").read_bytes(), ctype="text/html; charset=utf-8")
            if p == ["api", "state"]:
                return self.reply({"videos": ws.list_videos(), "frames": ws.list_frames(), "workspace": str(ws.root),
                                   "free": shutil.disk_usage(ws.root).free})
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
                return self.reply({"id": self.upload(q["name"])})
            d = self.json()
            if method == "POST" and p == ["api", "videos"]:
                return self.reply({"id": ws.add_video(d["path"])})
            if method == "POST" and p[1] == "videos" and len(p) == 3:
                ws.update_video(p[2], d)
                return self.reply(ok)
            if method == "POST" and p[1] == "marks" and len(p) == 3:
                ws.set_marks(p[2], d["ms"])
                return self.reply(ok)
            if method == "DELETE" and p[1] == "videos" and len(p) == 3:
                if self.jobs.job.running:
                    raise UserError("Đang có việc khác chạy, đợi xong rồi xoá")
                ws.delete_video(p[2], bool(d.get("keep_frames")))
                return self.reply(ok)
            if method == "POST" and p == ["api", "cut"]:
                if "every" in d:
                    self.jobs.start("cut", ws.cut_every, d["video"], d["every"], d.get("tags", {}))
                else:
                    self.jobs.start("cut", ws.cut_marks, d["video"], d.get("tags", {}))
                return self.reply(ok)
            if method == "POST" and p == ["api", "frames"]:
                ws.update_frames(d["ids"], d["set"])
                return self.reply(ok)
            if method == "POST" and p == ["api", "purge"]:
                return self.reply({"n": ws.purge_rejected()})
            if method == "POST" and p == ["api", "prelabel"]:
                self.jobs.start("prelabel", ws.prelabel, d["weights"], float(d.get("conf", 0.25)))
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

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):     # browsers drop video connections all the time
            super().handle_error(request, client_address)


def make_server(ws: Workspace, port: int) -> ThreadingHTTPServer:
    handler = type("H", (Handler,), {"ws": ws, "jobs": Jobs()})
    return Server(("127.0.0.1", port), handler)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", choices=["serve", "prelabel"], default="serve")
    ap.add_argument("--workspace", type=Path, default=Path("~/weather-labels"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--weights", help="prelabel: .pt file, or an Ultralytics name such as yolo26l.pt")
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
            print(ws.prelabel(Job(), a.weights, a.conf, a.imgsz, a.device))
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
