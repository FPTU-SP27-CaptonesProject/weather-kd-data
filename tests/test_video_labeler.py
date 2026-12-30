"""tools/video_labeler: cut -> edit -> export on a generated clip (needs ffmpeg, no network, no model)."""
import http.client
import importlib.util
import json
import shutil
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "video_labeler" / "labeler.py"
spec = importlib.util.spec_from_file_location("video_labeler", TOOL)
vl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vl)
pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def clip(path, src="testsrc2=s=640x360:r=10:d=6"):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", src, "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@pytest.fixture
def ws(tmp_path):
    return vl.Workspace(tmp_path / "ws")


@pytest.fixture
def cut(ws, tmp_path):
    p = clip(tmp_path / "abc.mp4")
    (tmp_path / "abc.info.json").write_text(json.dumps({"title": "T", "channel": "C", "webpage_url": "u", "license": "CC"}))
    vid = ws.add_video(str(p))
    ws.cut_every(vl.Job(), vid, 2, {"weather": "rain", "timeofday": "night"})
    return vid


BOX = {"x1": 100, "y1": 100, "x2": 200, "y2": 180, "cls": 0}


def test_sample_times():
    assert vl.sample_times(2, 6) == [0, 2, 4] and vl.sample_times(2.5, 6) == [0, 2.5, 5] and vl.sample_times(9, 6) == [0]
    assert vl.sample_times(2, 5, 1) == [1, 3] and vl.sample_times(0.1, 0.6, 0.3) == [0.3, 0.4, 0.5]
    with pytest.raises(vl.UserError):
        vl.sample_times(1, 3, 3)
    for every, duration in ((0, 5), (float("nan"), 5), (1, 0)):
        with pytest.raises(vl.UserError):
            vl.sample_times(every, duration)


def test_clean_boxes():
    got = vl.clean_boxes([{**BOX, "x1": 200, "x2": -5}, {**BOX, "x2": 101}], 640, 360)
    assert len(got) == 1 and (got[0]["x1"], got[0]["x2"]) == (0, 200)
    with pytest.raises(vl.UserError):
        vl.clean_boxes([{**BOX, "cls": 4}], 640, 360)


def test_cut_reads_metadata_and_is_repeatable(ws, cut):
    v, fr = ws.list_videos()[0], ws.list_frames()
    assert (v["channel"], v["license"], v["duration"]) == ("C", "CC", 6.0)
    assert [f["t"] for f in fr] == [0, 2, 4] and (fr[0]["width"], fr[0]["height"], fr[0]["weather"]) == (640, 360, "rain")
    ws.update_frames([fr[0]["id"]], {"boxes": [BOX]})
    ws.cut_every(vl.Job(), cut, 1, {})              # denser second cut keeps existing labels
    fr = ws.list_frames()
    assert [f["t"] for f in fr] == [0, 1, 2, 3, 4, 5] and len(fr[0]["boxes"]) == 1


def test_cut_ranges_with_their_own_tags(ws, tmp_path):
    vid = ws.add_video(str(clip(tmp_path / "r.mp4")))
    ws.cut_every(vl.Job(), vid, 1, {"timeofday": "daytime"}, 1, 3)
    ws.cut_every(vl.Job(), vid, 1, {"timeofday": "night"}, 3)          # no end: until the end of the video
    assert [(f["t"], f["timeofday"]) for f in ws.list_frames()] == [
        (1, "daytime"), (2, "daytime"), (3, "night"), (4, "night"), (5, "night")]


def test_cut_at_marks(ws, cut):
    ws.set_marks(cut, [{"ms": 3300, "weather": "snow", "timeofday": "night"}, {"ms": 2000, "weather": "fog"},
                       {"ms": 700, "weather": "fog"}, {"ms": 700, "weather": "clear"}, {"ms": 99000}])
    assert [(m["ms"], m["weather"]) for m in ws.list_videos()[0]["marks"]] == [(700, "clear"), (2000, "fog"), (3300, "snow"), (99000, "")]
    msg = ws.cut_marks(vl.Job(), cut)       # 2 s was cut before, 99 s is past the end
    assert msg == "Đã thêm 2 ảnh, 1 ảnh đã có từ trước nên giữ nguyên, 1 vị trí không đọc được"
    assert [(f["t"], f["weather"]) for f in ws.list_frames()] == [(0, "rain"), (.7, "clear"), (2, "rain"), (3.3, "snow"), (4, "rain")]
    assert ws.marks(cut) == []
    with pytest.raises(vl.UserError):
        ws.cut_marks(vl.Job(), cut)


def test_channel_stays_in_one_split(ws, cut, tmp_path):
    ws.update_video(cut, {"split": "test"})
    b = ws.add_video(str(clip(tmp_path / "b.mp4")))
    ws.update_video(b, {"split": "train"})
    ws.update_video(b, {"channel": "C"})                   # joins the channel -> takes its split
    assert {v["split"] for v in ws.list_videos()} == {"test"}
    ws.update_video(b, {"split": "val"})
    assert {v["split"] for v in ws.list_videos()} == {"val"}


@pytest.mark.parametrize("mode", ["mask", "drop", "keep"])
def test_export(ws, cut, mode):
    from PIL import Image

    a, b, c = [f["id"] for f in ws.list_frames()]
    ignore = {"x1": 90, "y1": 90, "x2": 400, "y2": 300, "cls": -1}
    ws.update_frames([a], {"boxes": [{**BOX, "difficult": True}, ignore], "status": "done"})
    ws.update_frames([b], {"boxes": [{**BOX, "cls": 1}], "status": "done"})
    with pytest.raises(vl.UserError):
        ws.export(vl.Job(), mode)                          # no split yet
    ws.update_video(cut, {"split": "train"})
    ws.export(vl.Job(), mode)
    out, = (ws.root / "results").iterdir()
    rows = {r["sample_id"]: r for r in map(json.loads, (out / "manifest.jsonl").read_text("utf-8").splitlines())}
    assert set(rows) == ({b} if mode == "drop" else {a, b})
    assert (out / rows[b]["label_path"]).read_text() == "1 0.234375 0.388889 0.156250 0.222222\n"
    assert rows[b]["weather_protocol"] == "rain" and rows[b]["group"] == "selfvideo:C" and rows[b]["timeofday"] == "night"
    if mode == "drop":
        return
    assert rows[a]["difficult"] == [True] and rows[a]["ignore_boxes"] == [[90, 90, 400, 300]]
    new, old = Image.open(out / rows[a]["image_path"]).convert("RGB"), Image.open(ws.image(ws.list_frames()[0])).convert("RGB")
    near = lambda p, q: all(abs(x - y) <= 6 for x, y in zip(p, q))  # noqa: E731
    assert new.size == (640, 360) and near(new.getpixel((150, 140)), old.getpixel((150, 140)))   # labelled car kept
    assert near(new.getpixel((300, 250)), (114, 114, 114) if mode == "mask" else old.getpixel((300, 250)))


def test_mask_keeps_brightness(ws, tmp_path):
    """A labelled vehicle inside an ignore region must look exactly as before."""
    from PIL import Image

    vid = ws.add_video(str(clip(tmp_path / "g.mp4", "color=0xD0C0B0:s=640x360:r=10:d=2")))
    ws.cut_every(vl.Job(), vid, 5, {"weather": "fog"})
    f = ws.list_frames()[0]
    out = tmp_path / "m.jpg"
    ws._mask(ws.image(f), out, [{"x1": 90, "y1": 90, "x2": 400, "y2": 300}], [BOX], 640, 360)
    new, old = Image.open(out).convert("RGB"), Image.open(ws.image(f)).convert("RGB")
    for xy in ((150, 140), (500, 50)):
        assert all(abs(p - q) <= 2 for p, q in zip(new.getpixel(xy), old.getpixel(xy)))
    assert all(abs(p - 114) <= 2 for p in new.getpixel((300, 250)))


def test_models_and_prelabel(ws, cut, monkeypatch, tmp_path):
    class Vec(list):
        def tolist(self):
            return list(self)

    class YOLO:
        names = {0: "person", 2: "car", 7: "truck", 9: "tank"}

        def __init__(self, w):
            if "broken" in w:
                raise RuntimeError("bad file")

        def predict(self, *a, classes, **k):
            assert classes == [2, 7]
            return [types.SimpleNamespace(boxes=types.SimpleNamespace(xyxy=Vec([[1, 1, 50, 50]]), cls=Vec([7.0]), conf=Vec([.9])))]

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=YOLO))
    a, b, c = [f["id"] for f in ws.list_frames()]
    ws.update_frames([a, b, c], {"status": "todo"})        # photos kept
    ws.update_frames([a], {"boxes": [BOX]})
    ws.update_frames([b], {"status": "cut"})
    for n in ("m.pt", "broken.pt"):
        (tmp_path / n).write_bytes(b"x")
    ws.add_model(vl.Job(), str(tmp_path / "m.pt"))
    with pytest.raises(vl.UserError):
        ws.add_model(vl.Job(), str(tmp_path / "broken.pt"))
    m, = ws.list_models()                                  # the broken one leaves nothing behind
    assert m["mapping"] == {"2": 0, "7": 1} and [p.name for p in (ws.root / "models").iterdir()] == ["m.pt"]
    ws.prelabel(vl.Job(), "m.pt")
    fr = {f["id"]: f["boxes"] for f in ws.list_frames()}
    assert [x["src"] for x in fr[a]] == ["human"] and fr[b] == [] and fr[c][0]["cls"] == 1 and fr[c][0]["src"] == "model"
    ws.update_frames([c], {"boxes": []})                   # a person deleted what the model drew: stays empty
    with pytest.raises(vl.UserError):
        ws.prelabel(vl.Job(), "m.pt")
    ws.update_frames([b], {"status": "done"})              # approved by mistake before any model ran, then reopened
    ws.update_frames([b], {"status": "todo"})
    ws.prelabel(vl.Job(), "m.pt")
    fr = {f["id"]: f["boxes"] for f in ws.list_frames()}
    assert len(fr[b]) == 1 and fr[c] == []


def test_upgrade_splits_photo_and_label_approval(ws, cut):
    ws.cut_every(vl.Job(), cut, 1, {})
    a, b, c, d, e, _ = [f["id"] for f in ws.list_frames()]
    ws.update_frames([a, c, d], {"status": "todo"})
    ws.update_frames([b, c], {"status": "done"})
    ws.update_frames([c, d], {"boxes": [BOX]})
    ws.update_frames([e], {"status": "rejected"})
    with ws.db() as db:
        db.execute("PRAGMA user_version=0")
        db.execute("UPDATE frames SET status='todo' WHERE status='cut'")       # 1.2 had no such state
    for _ in range(2):                                     # the second start changes nothing
        ws = vl.Workspace(ws.root)
        fr = [f["status"] for f in ws.list_frames()]
        assert fr == ["cut", "todo", "done", "todo", "rejected", "cut"]
    assert ws.list_frames()[1]["touched"] == 0


def test_guess_mapping():
    assert vl.guess_mapping({"0": "Car", "1": "LargeVehicle"}) == {"0": 0, "1": 1}
    assert vl.guess_mapping({"0": "traffic light", "1": "traffic sign", "2": "stop sign", "3": "Traffic_Sign", "4": "train"}) == {"0": 2, "1": 3, "2": 3, "3": 3}
    assert vl.guess_mapping({"0": "bus", "1": "train", "2": "Truck"}) == {"0": 1, "2": 1}
    assert vl.guess_mapping({"0": "vehicle"}) == {}


def test_upgrade_from_two_classes(ws, cut):
    """1.0 database: car labels stay, a model may only add lights / signs to frames a person already worked on."""
    a, b, c = [f["id"] for f in ws.list_frames()]
    ws.update_frames([a], {"boxes": [BOX], "status": "done"})
    with ws.db() as db:
        db.execute("INSERT INTO models VALUES('m.pt', ?, ?, 0)", (json.dumps({"0": "car", "1": "traffic light"}), '{"0": 0}'))
        db.execute("ALTER TABLE frames DROP COLUMN nclasses")
    ws = vl.Workspace(ws.root)
    fr = {f["id"]: f for f in ws.list_frames()}
    assert fr[a]["nclasses"] == 2 and fr[b]["nclasses"] == 4
    with ws.db() as db:
        mapping = json.loads(db.execute("SELECT mapping FROM models").fetchone()[0])
    assert mapping == {"0": 0, "1": 2}
    found = [{**BOX, "cls": k, "src": "model"} for k in (0, 2)]
    row = lambda i: {**fr[i], "boxes": json.dumps(fr[i]["boxes"])}  # noqa: E731
    got, _ = ws.merge(row(a), found, {0: 0, 1: 2}, "m.pt")
    assert [(x["cls"], x["src"]) for x in got] == [(0, "human"), (2, "model")]
    assert ws.merge({**row(a), "boxes": json.dumps(got)}, found, {1: 2}, "m.pt") is None      # added once
    assert ws.merge(row(a), found, {0: 0}, "m.pt") is None                                   # a car-only model has nothing to add
    got, names = ws.merge({**row(b), "boxes": json.dumps([found[1]]), "prelabel": "x.pt"}, [found[0]], {0: 0}, "m.pt")
    assert [x["cls"] for x in got] == [2, 0] and names == "x.pt + m.pt"                        # two models combined
    ws.update_frames([a, b], {"status": "done"})
    ws.update_frames([b], {"boxes": [BOX], "status": "todo"})   # approved, then reopened: still the person's
    fr = {f["id"]: f for f in ws.list_frames()}
    assert fr[a]["nclasses"] == 4 and ws.merge(row(b), found, {0: 0, 1: 2}, "m.pt") is None


def test_import_old(ws, cut, tmp_path, monkeypatch):
    fid = ws.list_frames()[0]["id"]
    ws.update_frames([fid], {"boxes": [BOX]})
    (ws.root / "exports").mkdir()
    (ws.root / "exports" / "20260101-000000").mkdir()
    monkeypatch.setattr(vl, "OLD_WORKSPACE", ws.root)
    new = vl.Workspace(tmp_path / "new")
    assert new.old_data()
    new.import_old(vl.Job())
    f = new.list_frames()[0]
    assert len(f["boxes"]) == 1 and new.image(f).is_file() and not new.old_data()
    assert (new.root / "results" / "20260101-000000").is_dir() and (ws.root / "labels.db").is_file()


def test_delete_keeps_files_outside_workspace(ws, cut, tmp_path):
    ws.delete_video(cut, keep_frames=False)
    assert (tmp_path / "abc.mp4").exists() and not ws.list_videos() and not (ws.root / "frames" / cut).exists()


def test_http(ws, cut):
    srv = vl.make_server(ws, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def req(method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1])
        c.request(method, path, body, headers)
        r = c.getresponse()
        return r.status, r.read(), r

    try:
        assert req("GET", "/")[0] == 200
        assert req("GET", "/api/state", Host="evil.example")[0] == 403
        assert req("POST", "/api/purge", "{}")[0] == 403                     # another site cannot set X-Labeler
        ws.update_video(cut, {"split": "train"})
        ws.update_frames([f["id"] for f in ws.list_frames()], {"status": "done"})
        ws.export(vl.Job())
        name = json.loads(req("GET", "/api/results")[1])[0]["name"]
        row = json.loads(req("GET", f"/api/results/{name}")[1])[0]
        assert req("GET", f"/result/{name}/{row['image_path']}")[0] == 200
        assert req("GET", f"/result/{name}/images/train/..%2f..%2fmanifest.jsonl")[0] == 404
        assert req("GET", "/api/results/..")[0] == 400
        assert req("GET", "/image/..%2f..%2flabels.db")[0] == 404
        s, body, r = req("GET", f"/video/{cut}", Range="bytes=10-19")
        assert s == 206 and len(body) == 10 and r.getheader("Content-Range").startswith("bytes 10-19/")
        s, body, _ = req("PUT", "/api/upload?name=..%2Fx.mp4", (ws.root.parent / "abc.mp4").read_bytes(), **{"X-Labeler": "1"})
        assert s == 200 and [p.name for p in (ws.root / "videos").iterdir()] == ["_x.mp4"]
        assert req("PUT", "/api/upload?name=bad.mp4", b"nope", **{"X-Labeler": "1"})[0] == 400
        assert not (ws.root / "videos" / "bad.mp4").exists()
    finally:
        srv.shutdown()
        srv.server_close()


def test_upgrade_marks_without_tags(ws, cut):
    with ws.db() as c:                                     # the marks table of 1.1
        c.executescript("DROP TABLE marks; CREATE TABLE marks(video_id TEXT NOT NULL, ms INT NOT NULL, PRIMARY KEY(video_id, ms));")
        c.execute("INSERT INTO marks VALUES(?, 700)", (cut,))
    new = vl.Workspace(ws.root)
    assert new.marks(cut) == [{"ms": 700, "weather": "", "timeofday": ""}] and len(new.list_frames()) == 3


def test_photos_from_disk(ws, cut, tmp_path):
    from PIL import Image

    im = Image.effect_noise((500, 300), 60).convert("RGB")
    exif = im.getexif()
    exif[0x112] = 6                                        # phone held upright
    im.save(tmp_path / "a.jpg", exif=exif)
    im.save(tmp_path / "b.jpg")
    im.convert("RGBA").save(tmp_path / "c.png")
    (tmp_path / "bad.png").write_bytes(b"x")
    with pytest.raises(vl.UserError):
        ws.add_image(tmp_path / "bad.png", "bad.png")
    assert len(ws.list_videos()) == 1                      # a broken photo leaves no empty source
    src = ws.add_image(tmp_path / "a.jpg", "mưa.jpg")["id"]
    assert not ws.add_image(tmp_path / "a.jpg", "again.jpg", src)["added"]
    for n in ("b.jpg", "c.png"):
        assert ws.add_image(tmp_path / n, n, src) == {"id": src, "added": True}
    with pytest.raises(vl.UserError):
        ws.add_image(tmp_path / "b.jpg", "b.jpg", cut)     # not into a video
    fr = [f for f in ws.list_frames() if f["video_id"] == src]
    assert [(f["name"], f["width"], f["height"], f["status"]) for f in fr] == [
        ("mưa.jpg", 300, 500, "cut"), ("b.jpg", 500, 300, "cut"), ("c.png", 500, 300, "cut")]
    for f in fr:
        with Image.open(ws.image(f)) as got:
            assert got.size == (f["width"], f["height"]) and not got.getexif() and ws.thumb(f).is_file()
    assert ws.image(fr[1]).read_bytes() == (tmp_path / "b.jpg").read_bytes()
    ws.update_video(src, {"split": "train"})
    ws.update_frames([fr[0]["id"]], {"status": "done", "weather": "rain"})
    ws.export(vl.Job())
    out, = (ws.root / "results").iterdir()
    row, = map(json.loads, (out / "manifest.jsonl").read_text("utf-8").splitlines())
    assert row["provenance"]["file"] == "mưa.jpg" and row["provenance"]["time_s"] is None
    assert vl.re.fullmatch(r"[\w-]+\.jpg", Path(row["image_path"]).name)
    ws.delete_video(src, keep_frames=False)
    assert ws.root.is_dir() and (tmp_path / "a.jpg").is_file() and [v["id"] for v in ws.list_videos()] == [cut]


def test_upgrade_real_1_2_database(ws, cut, tmp_path):
    """Open a workspace written by the released 1.2 code."""
    with ws.db() as c:
        for t, k in (("videos", "kind"), ("frames", "name")):
            c.execute(f"ALTER TABLE {t} DROP COLUMN {k}")
        c.execute("PRAGMA user_version=0")
        c.execute("UPDATE frames SET status='done', touched=1")
    new = vl.Workspace(ws.root)
    assert [(f["status"], f["touched"], f["name"]) for f in new.list_frames()] == [("todo", 0, "")] * 3
    assert new.list_videos()[0]["kind"] == "video" and new.list_videos()[0]["exists"]
