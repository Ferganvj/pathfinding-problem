"""Setting up with a phone, against a fake one: a real MJPEG stream over HTTP, as IP-camera
apps send, showing the rendered table."""
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from perception.calibrate import Photographer, board_image, board_size_mm, calibrate
from perception.pipeline import DetectParams, Perception
from perception.rig import CameraModel, Pose, TableSpec
from perception.sheets import K, pages, save_pdf
from perception.synth import Realism, Renderer, Scene, default_rig, render_board
from scripts import calibrate as tool
from sources.camera import CameraSource, without_password

SPEC, CAM, POSE = default_rig()


class FakePhone:
    """Serves the frames `next_frame()` returns, one after another."""

    def __init__(self, next_frame, fps=25):
        phone = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while not phone.off:
                        data = cv2.imencode(".jpg", next_frame(), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(data) + data + b"\r\n")
                        time.sleep(1 / fps)
                except OSError:
                    pass

            def log_message(self, *a):
                pass
        self.off = False
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}/video"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.off = True
        self.server.shutdown()
        self.server.server_close()


def board_views(n, seed=0):
    """Frames of someone showing the printed board: each pose held for a few frames."""
    rng = np.random.default_rng(seed)
    (w, h), img = board_size_mm(), board_image(6)
    views = []
    while len(views) < n:
        R = cv2.Rodrigues(np.radians(rng.uniform([-32, -32, -20], [32, 32, 20])))[0]
        z = rng.uniform(330, 560)
        at = np.array([rng.uniform(-0.28, 0.28) * z, rng.uniform(-0.14, 0.14) * z, z])
        views.append(render_board(CAM, Pose(R, at - R @ np.array([w / 2, h / 2, 0])), img, (w, h), rng))
    return views


# --- printing ---------------------------------------------------------------------------------------

def test_the_sheets_have_real_sizes_and_readable_markers(tmp_path):
    board, corners = pages(SPEC)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    found, ids, _ = det.detectMarkers(np.array(corners))
    assert sorted(ids.ravel().tolist()) == sorted(SPEC.corner_ids)
    for c in found:
        q = c.reshape(4, 2)
        assert np.hypot(*(q[1] - q[0])) / K == pytest.approx(SPEC.corner_marker_mm, abs=0.3)
        assert abs(q[1][1] - q[0][1]) < 3 and q[1][0] > q[0][0]              # the right way up
    assert len(cv2.aruco.ArucoDetector(det.getDictionary()).detectMarkers(np.array(board))[1]) == 17
    f = tmp_path / "sheets.pdf"
    assert save_pdf(f, SPEC, robots=12) == 4
    assert b"841.88" in f.read_bytes() and b"595.27" in f.read_bytes()       # A4 landscape, in points


# --- calibration photos --------------------------------------------------------------------------------

def test_the_photographer_wants_sharp_still_and_different_views():
    a, b = board_views(2)
    p = Photographer(want=3)
    assert p.offer(np.full((720, 1280, 3), 200, np.uint8)) == "show the whole board"
    assert p.offer(a) == "hold still"                            # only just seen
    assert p.offer(a).startswith("photo 1")
    assert "move or tilt" in p.offer(a)
    assert p.offer(b) == "hold still"
    assert p.offer(b).startswith("photo 2") and not p.done
    soft = cv2.GaussianBlur(board_views(3, seed=5)[2], (0, 0), 3.5)
    p.offer(soft)
    assert "photo" not in p.offer(soft) and len(p.taken) == 2


def test_photos_of_different_sizes_are_refused():
    a = board_views(1)[0]
    with pytest.raises(ValueError, match="different sizes"):
        calibrate([a, cv2.resize(a, (1920, 1080))])


def test_from_the_stream_to_a_calibrated_lens(tmp_path, capsys):
    views, start = board_views(24), time.monotonic()
    show = lambda: views[int((time.monotonic() - start) / 0.5) % len(views)]        # half a second each
    with FakePhone(show, fps=40) as phone:
        tool.main(["photos", "--device", phone.url, "--out", str(tmp_path / "photos"), "--count", "12"])
    assert len(list((tmp_path / "photos").glob("*.png"))) == 12
    tool.main(["camera", "--images", str(tmp_path / "photos"), "--out", str(tmp_path / "camera.json")])
    got = CameraModel.load(tmp_path / "camera.json")
    assert got.size == CAM.size and got.rms_px < 1.0
    assert got.K[0, 0] == pytest.approx(CAM.K[0, 0], rel=0.02)
    with pytest.raises(SystemExit, match="already has photos"):
        tool.main(["photos", "--device", "x", "--out", str(tmp_path / "photos")])


# --- is the rig ready? -------------------------------------------------------------------------------------

def check(frame, tmp_path, cam=CAM, extra=()):
    cam.save(tmp_path / "camera.json")
    with FakePhone(frame) as phone:
        return tool.main(["check", "--device", phone.url, "--camera", str(tmp_path / "camera.json"), "--seconds", "1.5", *extra])


def test_check_says_a_good_rig_is_ready(tmp_path, capsys):
    rend = Renderer(SPEC, CAM, POSE, seed=2, realism=Realism.preset("indoor"))
    assert check(lambda: rend.render(Scene()), tmp_path, extra=["--save", str(tmp_path / "p.png")]) == 0
    out = capsys.readouterr().out
    assert "Ready." in out and "78 cm above" in out and "FIX" not in out and (tmp_path / "p.png").exists()


@pytest.mark.parametrize("fault,says", [("covered", "2 (bottom right)"), ("portrait", "sideways"), ("size", "calibration is for"),
                                        ("exposure", "lock exposure")])
def test_check_says_what_to_fix(tmp_path, capsys, fault, says):
    rend, n = Renderer(SPEC, CAM, POSE, seed=2), []

    def frame():
        n.append(1)
        img = rend.render(Scene(cover_corners=(2,) if fault == "covered" else (),
                                gain=1 - 0.2 * (len(n) // 8 % 2) if fault == "exposure" else 1.0))
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE) if fault == "portrait" else img
    cam = CameraModel(CAM.K, CAM.dist, (1920, 1080)) if fault == "size" else CAM
    assert check(frame, tmp_path, cam) == 1
    assert says in capsys.readouterr().out


def test_a_picture_of_the_wrong_size_stops_everything():
    per = Perception(SPEC, CAM, DetectParams())
    big = np.zeros((1080, 1920, 3), np.uint8)
    ok, why = per.capture_reference([big])
    assert not ok and "1920×1080" in why
    snap = per.process(big, 0.0)
    assert not snap.healthy and "calibration is for 1280×720" in snap.note


# --- live ----------------------------------------------------------------------------------------------------

def test_the_password_stays_off_the_screen():
    assert without_password("rtsp://me:secret@192.168.1.20:8554/live") == "rtsp://192.168.1.20:8554/live"
    assert without_password("http://192.168.1.20:8080/video") == "http://192.168.1.20:8080/video" and without_password(0) == "0"


def test_recording_a_session_from_the_stream(tmp_path, capsys):
    from scripts import record_session
    from sources.replay import ReplaySource
    rend = Renderer(SPEC, CAM, POSE, seed=2)
    with FakePhone(lambda: rend.render(Scene())) as phone:
        record_session.main(["--device", phone.url.replace("//", "//me:secret@"), "--seconds", "1", "--out", str(tmp_path)])
    folder = next(p for p in tmp_path.iterdir() if p.is_dir())
    assert len(list(ReplaySource(folder))) >= 5
    assert "secret" not in capsys.readouterr().out and "secret" not in (folder / "meta.json").read_text()


def test_the_live_loop_on_a_phone_stream(tmp_path):
    from live.app import LiveApp, LiveSettings
    from world import BLOCKED
    rend, scene = Renderer(SPEC, CAM, POSE, seed=2, realism=Realism.preset("phone")), [Scene()]
    from perception.synth import Box
    with FakePhone(lambda: rend.render(scene[0]), fps=15) as phone:
        app = LiveApp(CameraSource(phone.url), SPEC, CAM, LiveSettings(robots=2)).start()
        try:
            assert app.source.latest(timeout=10) is not None
            ok, why = app.capture_reference(timeout=10)
            assert ok, why
            scene[0] = Scene(boxes=[Box(305, 205, 345, 245)])
            end = time.monotonic() + 15
            while time.monotonic() < end and (6, 4) not in app.engine.walls:
                app.update()
                time.sleep(0.01)
            assert app.snapshot.states[4, 6] == BLOCKED
        finally:
            app.stop()
