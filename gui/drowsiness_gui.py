"""Drowsiness and Yawn Detection - desktop GUI.

Run from anywhere:

    python gui/drowsiness_gui.py

The GUI does NOT re-implement any detection logic. It reuses `src/live_camera.py`
(the `Live` class, `numbers()`, `beep()` and the settings) and only adds the window,
the status banner, the live metrics, the chart, the event log and the controls around it.
Nothing in `src/` is modified, and everything the GUI writes goes to `gui/output/`.
"""
import csv
import os
import sys
import time
import queue
import subprocess
import threading
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path

# live_camera.py expects to be run from the repository root (it uses relative paths such
# as "models/eye_model.joblib") and imports its sibling modules from src/.
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import mediapipe as mp
import numpy as np

import live_camera as lc  # the existing code: models, calibration, alert rule, beep
from preview_eye_landmarks import LEFT_EYE, RIGHT_EYE

NAN = float("nan")
OUTPUT = ROOT / "gui" / "output"
MAX_W, MAX_H = 1100, 800      # largest video size sent to the window
HIST_LEN = 240                # chart samples (4 per second -> last 60 seconds)
ALERT_STATES = ("SLEEP", "HEAD DOWN")
LIPS = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185)
EYE_CONTOURS = ((33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
                (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398))
FONT = "Segoe UI" if os.name == "nt" else "Helvetica"

# ----------------------------------------------------------------------------- theme
THEMES = {
    "dark": dict(bg="#060a11", panel="#0b121c", panel2="#101a28", border="#1c2b40", text="#dbe4f0",
                 muted="#7f8da3", accent="#3bd5ec", eye="#ff4d5e", yawn="#ffb020", idle="#16202e",
                 green="#2ee66b", red="#ff3b4a", blue="#3b9bff", orange="#ffb020"),
    "light": dict(bg="#eef2f8", panel="#ffffff", panel2="#e5ebf4", border="#c9d3e2", text="#17202e",
                  muted="#5a6a82", accent="#0a8fa8", eye="#d6334a", yawn="#d98200", idle="#b8c4d6",
                  green="#159947", red="#d92b3d", blue="#2f6df0", orange="#d98200"),
}
T = dict(THEMES["dark"])      # the active palette
FONT = HEAD = "Segoe UI"      # replaced at start-up by the best fonts that are installed

BANNERS = {                   # title, sub-title, colour name in the palette
    "OFF": ("Camera off", "Press Start to begin", None),
    "STARTING": ("Starting...", "Opening the source and loading the models", None),
    "CALIBRATING": ("Calibrating", "Look at the camera: eyes open, mouth closed", "blue"),
    "MONITORING": ("Monitoring", "Driver is alert", "green"),
    "YAWN": ("Yawn detected", "Yawn recognised - no alert", "orange"),
    "SLEEP": ("SLEEP ALERT!", "Eyes have been closed too long", "red"),
    "HEAD DOWN": ("HEAD DOWN ALERT!", "Head tilted down or face lost", "red"),
}
LOG_TEXT = {"CALIBRATING": "Calibrating", "MONITORING": "Monitoring", "YAWN": "Yawn detected (no alert)",
            "SLEEP": "SLEEP ALERT", "HEAD DOWN": "HEAD DOWN ALERT"}
# drawn on the video (BGR)
STATE_BGR = {"CALIBRATING": (255, 155, 59), "MONITORING": (107, 230, 46), "YAWN": (32, 176, 255),
             "SLEEP": (74, 59, 255), "HEAD DOWN": (74, 59, 255)}
CYAN, HUD_GRAY, BOX_WHITE = (236, 213, 59), (150, 160, 172), (232, 236, 240)
OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
        150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)


def blend(base, top, alpha):
    """Mix two #rrggbb colours: alpha=0 gives base, alpha=1 gives top."""
    a, b = [[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in (base, top)]
    return "#%02x%02x%02x" % tuple(round(x * (1 - alpha) + y * alpha) for x, y in zip(a, b))


def log_color(kind):
    return {"CALIBRATING": T["blue"], "MONITORING": T["green"], "YAWN": T["yawn"], "SLEEP": T["eye"],
            "HEAD DOWN": T["eye"], "error": T["eye"]}.get(kind, T["muted"])


def rounded(canvas, x0, y0, x1, y1, r, **options):
    points = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1, x0 + r, y1, x0, y1,
              x0, y1 - r, x0, y0 + r, x0, y0]
    return canvas.create_polygon(points, smooth=True, **options)


# ----------------------------------------------------------------------------- helpers
def draw_hud(img):
    """Camera-style frame on the video: corner brackets, a ruler on top and small crosshairs."""
    h, w = img.shape[:2]
    m, n, thick = int(0.03 * w), int(0.05 * w), max(2, w // 450)
    for (cx, cy), (dx, dy) in (((m, m), (1, 1)), ((w - m, m), (-1, 1)), ((m, h - m), (1, -1)), ((w - m, h - m), (-1, -1))):
        cv2.line(img, (cx, cy), (cx + dx * n, cy), HUD_GRAY, thick, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * n), HUD_GRAY, thick, cv2.LINE_AA)
    step = max(4, w // 110)
    for i in range(-20, 21):
        x = w // 2 + i * step
        cv2.line(img, (x, m), (x, m + (step if i % 5 == 0 else step // 2)), HUD_GRAY, 1, cv2.LINE_AA)
    arm = max(5, w // 90)
    for cx, cy in ((m, h // 2), (w - m, h // 2), (w // 2, h - m)):
        cv2.line(img, (cx - arm, cy), (cx + arm, cy), HUD_GRAY, 1, cv2.LINE_AA)
        cv2.line(img, (cx, cy - arm), (cx, cy + arm), HUD_GRAY, 1, cv2.LINE_AA)


def draw_tag(img, text, x, y, color, scale):
    """Small label with a dark tinted background, like the 'EYES: CLOSED' tag."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    pad = max(4, int(th * 0.5))
    layer = img.copy()
    cv2.rectangle(layer, (x, y - th // 2 - pad), (x + tw + 2 * pad, y + th // 2 + pad), color, -1)
    cv2.addWeighted(layer, 0.30, img, 0.70, 0, img)
    cv2.rectangle(img, (x, y - th // 2 - pad), (x + tw + 2 * pad, y + th // 2 + pad), color, 1, cv2.LINE_AA)
    cv2.putText(img, text, (x + pad, y + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def annotate(frame, result, state, details=True, eyes_closed=None):
    """Mirror the frame and draw the HUD, the face box and (optionally) the eye boxes and landmark dots."""
    img = cv2.flip(frame, 1)
    h, w = img.shape[:2]
    thick = max(2, w // 400)
    color = STATE_BGR.get(state, CYAN)
    draw_hud(img)
    if not result.face_landmarks:
        text = "NO FACE DETECTED"
        scale = max(0.5, w / 1000)
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(img, text, ((w - tw) // 2, h - h // 9), cv2.FONT_HERSHEY_SIMPLEX, scale, STATE_BGR["YAWN"], 2, cv2.LINE_AA)
    else:
        pts = np.array([[(1 - p.x) * w, p.y * h] for p in result.face_landmarks[0]])
        if details:
            cv2.polylines(img, [pts[list(OVAL)].astype(np.int32).reshape(-1, 1, 2)], True, CYAN, 1, cv2.LINE_AA)
            radius = max(1, w // 450)
            for i in OVAL:
                cv2.circle(img, (int(pts[i][0]), int(pts[i][1])), radius, CYAN, -1, cv2.LINE_AA)
            eye_color = STATE_BGR["SLEEP"] if eyes_closed else STATE_BGR["MONITORING"]
            right_edge = 0
            for idx in EYE_CONTOURS:
                lo, hi = pts[list(idx)].min(axis=0), pts[list(idx)].max(axis=0)
                half_w = (hi[0] - lo[0]) * 0.62
                half_h = max((hi[1] - lo[1]) * 1.1, (hi[0] - lo[0]) * 0.32)
                cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
                cv2.rectangle(img, (int(cx - half_w), int(cy - half_h)), (int(cx + half_w), int(cy + half_h)),
                              eye_color, max(2, w // 500), cv2.LINE_AA)
                if cx > right_edge:
                    right_edge, tag_x, tag_y = cx, int(cx + half_w + w * 0.012), int(cy)
            if eyes_closed is not None:
                draw_tag(img, "EYES: CLOSED" if eyes_closed else "EYES: OPEN", tag_x, tag_y, eye_color, max(0.4, w / 1500))
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        pad = 0.06 * max(x1 - x0, y1 - y0)
        x0, y0, x1, y1 = int(x0 - pad), int(y0 - pad), int(x1 + pad), int(y1 + pad)
        n = int(0.22 * min(x1 - x0, y1 - y0))
        box = color if state in ("YAWN", *ALERT_STATES) else BOX_WHITE
        for (cx, cy), (dx, dy) in (((x0, y0), (1, 1)), ((x1, y0), (-1, 1)), ((x0, y1), (1, -1)), ((x1, y1), (-1, -1))):
            cv2.line(img, (cx, cy), (cx + dx * n, cy), box, thick + 1, cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx, cy + dy * n), box, thick + 1, cv2.LINE_AA)
    if state in ALERT_STATES:
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), STATE_BGR["SLEEP"], max(6, w // 90))
    return img


def save_png(path, image):
    ok, buffer = cv2.imencode(".png", image)      # works with any characters in the path
    if ok:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buffer.tobytes())
    return ok


def open_folder(path):
    path.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


class BlinkCounter:
    """Rough blink-rate estimate from the raw eye openness. Display only: it never affects the alerts."""

    def __init__(self):
        self.buffer, self.blinks, self.closed_since, self.first = deque(), deque(), None, None
        self.closed_now = None

    def update(self, t, left, right):
        try:
            ear = (float(left) + float(right)) / 2
        except (TypeError, ValueError):
            self.closed_since = self.closed_now = None
            return
        self.first = t if self.first is None else self.first
        self.buffer.append((t, ear))
        while self.buffer and t - self.buffer[0][0] > 20:
            self.buffer.popleft()
        if t - self.buffer[0][0] < 3:
            return
        baseline = np.percentile([e for _, e in self.buffer], 85)
        closed = ear < 0.72 * baseline
        self.closed_now = bool(closed)
        if closed and self.closed_since is None:
            self.closed_since = t
        elif not closed and self.closed_since is not None:
            if 0.04 <= t - self.closed_since <= 0.6:
                self.blinks.append(t)
            self.closed_since = None
        while self.blinks and t - self.blinks[0] > 60:
            self.blinks.popleft()

    def rate(self, t):
        window = min(60.0, t - self.first) if self.first is not None else 0.0
        return len(self.blinks) * 60 / window if window >= 10 else None


# ----------------------------------------------------------------------------- worker
class Engine(threading.Thread):
    """Captures frames, runs live_camera.Live on them and publishes snapshots for the GUI."""

    def __init__(self, source, sound_on, auto_capture, size_fn, details=None):
        super().__init__(daemon=True)
        self.source = source              # int = camera index, str = video file path
        self.sound_on, self.auto_capture = sound_on, auto_capture    # threading.Event shared with the GUI
        self.size_fn = size_fn            # returns the (width, height) the video panel can show
        self.details = details or threading.Event()   # set = also highlight eyes and mouth
        self.snapshots = queue.Queue(maxsize=2)
        self.events = queue.Queue()
        self.commands = queue.Queue()
        self.stop_flag = threading.Event()
        self.session = datetime.now().strftime("%Y%m%d_%H%M%S")

    def stop(self):
        self.stop_flag.set()

    def event(self, kind, text="", extra=""):
        self.events.put((time.strftime("%H:%M:%S"), kind, text, extra))

    def publish(self, snap):
        try:
            self.snapshots.put_nowait(snap)
        except queue.Full:                # GUI is behind: drop the oldest frame
            try:
                self.snapshots.get_nowait()
            except queue.Empty:
                pass
            try:
                self.snapshots.put_nowait(snap)
            except queue.Full:
                pass

    def open_source(self):
        if isinstance(self.source, int):
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(self.source)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.source)
            return cap
        return cv2.VideoCapture(self.source)

    def run(self):
        try:
            self.loop()
        except Exception as error:        # show it in the GUI instead of dying silently
            self.event("error", f"{type(error).__name__}: {error}")
        finally:
            self.event("stopped")

    def open_log(self):
        try:
            folder = OUTPUT / "logs"
            folder.mkdir(parents=True, exist_ok=True)
            handle = open(folder / f"session_{self.session}.csv", "w", newline="", encoding="utf-8")
            writer = csv.writer(handle)
            writer.writerow(["time", "elapsed_s", "event", "state", "eye_model", "yawn_model", "head_pitch_deg",
                             "face_detected", "blinks_per_min", "alerts", "yawns", "detail"])
            return handle, writer
        except OSError as error:
            self.event("info", f"Could not create the CSV log: {error}")
            return None, None

    def loop(self):
        if not os.path.exists(lc.TASK):
            self.event("info", "Downloading the face model (one time, about 4 MB)...")
            os.makedirs("models", exist_ok=True)
            urllib.request.urlretrieve(lc.URL, lc.TASK)

        is_file = not isinstance(self.source, int)
        cap = self.open_source()
        log_file, log = None, None
        try:
            if not cap.isOpened():
                what = f"video file '{Path(self.source).name}'" if is_file else f"camera {self.source}"
                self.event("error", f"Cannot open {what}.")
                return
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if src_fps != src_fps or src_fps < 1:
                src_fps = 30.0

            live, blinks = lc.Live(), BlinkCounter()
            log_file, log = self.open_log()
            options = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=lc.TASK),
                output_facial_transformation_matrixes=True)
            yawns, last_beep, prev_state, last_row = 0, 0.0, None, 0.0
            fps, last_tick, last_pub = 0.0, time.perf_counter(), 0.0
            started, frame_idx, t_first, last_full = time.perf_counter(), 0, None, None

            def log_row(kind, detail, elapsed, state, rate, face):
                if log:
                    log.writerow([datetime.now().isoformat(timespec="seconds"), f"{elapsed:.1f}", kind, state,
                                  f"{live.eye_p:.3f}", f"{live.yawn_p:.3f}", f"{live.head:.1f}", int(face),
                                  "" if rate is None else f"{rate:.1f}", live.alerts, yawns, detail])
                    log_file.flush()

            def capture(label):
                if last_full is None:
                    return
                name = f"{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                if save_png(OUTPUT / "captures" / name, last_full):
                    self.event("info", f"Saved snapshot: {name}")

            with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
                while not self.stop_flag.is_set():
                    while not self.commands.empty():
                        command = self.commands.get_nowait()
                        if command == "recalibrate":
                            live.restart()
                            live.state, live.eye_p, live.yawn_p, live.head = "CALIBRATING", NAN, NAN, NAN
                            live.eye_hist, live.yawn_hist = [], []
                            prev_state = None
                            self.event("info", "Recalibrating...")
                        elif command == "reset":
                            live.alerts, yawns = 0, 0
                            self.event("info", "Counters reset.")
                        elif command == "snapshot":
                            capture("snapshot")

                    ok, frame = cap.read()
                    if not ok:
                        self.event("info" if is_file else "error",
                                   "Video finished." if is_file else "The camera stopped sending frames.")
                        break
                    now = time.perf_counter()
                    if is_file:           # play a video file in real time
                        t = frame_idx / src_fps
                        wait = started + t - now
                        if wait > 0:
                            time.sleep(wait)
                    else:
                        t = now
                    frame_idx += 1
                    t_first = t if t_first is None else t_first

                    height, width = frame.shape[:2]
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    result = detector.detect(image)
                    row = lc.numbers(result, width, height)
                    blinks.update(t, row["left_ear"] or None, row["right_ear"] or None)
                    try:
                        state = live.update(t, row)
                    except Exception as error:
                        self.event("error", f"Internal error ({type(error).__name__}: {error}) - recalibrating.")
                        live.restart()
                        live.state = state = "CALIBRATING"

                    elapsed, face, rate = t - t_first, bool(row["face_detected"]), blinks.rate(t)
                    last_full = annotate(frame, result, state, self.details.is_set(), blinks.closed_now)
                    if state != prev_state:
                        if state == "YAWN":
                            yawns += 1
                        self.event(state, "", live.why if state == "YAWN" else "")
                        log_row(state, live.why if state == "YAWN" else "", elapsed, state, rate, face)
                        if state in ALERT_STATES and prev_state not in ALERT_STATES and self.auto_capture.is_set():
                            capture(f"alert_{state.replace(' ', '_')}")
                        prev_state = state
                    if elapsed - last_row >= 1.0:
                        last_row = elapsed
                        log_row("", "", elapsed, state, rate, face)
                    if state in ALERT_STATES and self.sound_on.is_set() and time.perf_counter() - last_beep > 1.0:
                        lc.beep()
                        last_beep = time.perf_counter()

                    tick = time.perf_counter()
                    fps = 1 / max(tick - last_tick, 1e-6) if fps == 0 else 0.9 * fps + 0.1 / max(tick - last_tick, 1e-6)
                    last_tick = tick
                    if tick - last_pub < 1 / 30:      # the window never needs more than ~30 images a second
                        continue
                    last_pub = tick
                    box_w, box_h = self.size_fn()
                    scale = min(min(box_w, MAX_W) / width, min(box_h, MAX_H) / height)
                    size = (max(2, round(width * scale)), max(2, round(height * scale)))
                    shown = cv2.resize(last_full, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
                    ppm = f"P6 {size[0]} {size[1]} 255\n".encode() + cv2.cvtColor(shown, cv2.COLOR_BGR2RGB).tobytes()
                    progress = 1.0
                    if live.baseline is None:
                        progress = min(1.0, (live.times[-1] if live.times else 0.0) / (lc.ARGS.calibration_seconds + 0.5))
                    self.publish(dict(
                        ppm=ppm, state=state, eye_p=float(live.eye_p), yawn_p=float(live.yawn_p),
                        head=float(live.head), alerts=int(live.alerts), yawns=yawns, why=live.why,
                        face=face, fps=fps, progress=progress, elapsed=elapsed, blink_rate=rate,
                        eye_thr=float(live.eye["threshold"]), yawn_thr=float(live.yawn["threshold"])))
        finally:
            cap.release()
            if log_file:
                log_file.close()


# ----------------------------------------------------------------------------- GUI
class Card(tk.Canvas):
    """Rounded metric card whose border glows when the value needs attention."""

    def __init__(self, parent, title):
        super().__init__(parent, height=82, bg=T["bg"], highlightthickness=0)
        self.title, self.content = title, ("-", " ", None, False)
        self.bind("<Configure>", lambda e: self.draw())

    def set(self, value, sub=" ", color=None, flag=False):
        content = (value, sub, color, flag)
        if content != self.content:
            self.content = content
            self.draw()

    def draw(self):
        value, sub, color, flag = self.content
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 30:
            return
        lit = flag and color
        edge = color if lit else T["border"]
        if lit:
            rounded(self, 1, 1, w - 1, h - 1, 11, outline=blend(T["bg"], edge, 0.35), fill="", width=3)
        rounded(self, 3, 3, w - 3, h - 3, 9, outline=edge, fill=T["panel"], width=2 if lit else 1)
        self.create_text(16, 17, anchor="w", text=self.title, fill=T["muted"], font=(FONT, 8, "bold"))
        self.create_text(16, 41, anchor="w", text=value, fill=color or T["text"], font=(HEAD, 17, "bold"))
        self.create_text(16, 64, anchor="w", text=sub, fill=T["muted"], font=(FONT, 8))


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        global FONT, HEAD
        import tkinter.font as tkfont
        installed = set(tkfont.families(self))
        FONT = next((f for f in ("Segoe UI", "SF Pro Text", "Helvetica Neue", "Helvetica") if f in installed), "TkDefaultFont")
        HEAD = next((f for f in ("Rajdhani", "Bahnschrift", "Segoe UI Semibold", FONT) if f in installed), FONT)
        self.title("Driver Drowsiness and Yawn Detection")
        self.geometry("1280x840")
        self.minsize(1100, 740)
        self.theme = "dark"
        self.engine = None
        self.stopping = False
        self.photo = None
        self.video_path = None
        self.video_size = (640, 480)
        self.fullscreen = False
        self.sound_on, self.auto_capture, self.details = threading.Event(), threading.Event(), threading.Event()
        self.sound_on.set()
        self.details.set()
        self.hist = deque(maxlen=HIST_LEN)
        self.thresholds = (None, None)
        self.last_snapshot = None
        self.log_entries = []
        self.source_values = ["Camera 0", "Camera 1", "Camera 2", "Video file..."]
        self.source_text = "Camera 0"
        self.previous_source = "Camera 0"
        self.state_name = "OFF"

        self.build_all()
        self.bind_all("<KeyPress-r>", lambda e: self.recalibrate())
        self.bind_all("<KeyPress-s>", lambda e: self.snapshot())
        self.bind_all("<KeyPress-q>", lambda e: self.on_close())
        self.bind_all("<F11>", lambda e: self.toggle_fullscreen())
        self.bind_all("<Escape>", lambda e: self.toggle_fullscreen(False))
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(15, self.poll)
        self.after(250, self.chart_tick)

    # ---- (re)build the whole window, used at start and when the theme changes
    def build_all(self):
        for child in self.winfo_children():
            child.destroy()
        self.configure(bg=T["bg"])
        self.setup_style()
        self.build()
        self.restore()

    def setup_style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        edge = blend(T["border"], T["accent"], 0.55)

        def button(name, fill, fg, line, hover):
            s.configure(name, background=fill, foreground=fg, bordercolor=line, lightcolor=line, darkcolor=line,
                        focusthickness=0, focuscolor=fill, padding=(14, 9), font=(FONT, 10, "bold"), relief="flat",
                        borderwidth=1)
            s.map(name, background=[("active", hover), ("disabled", T["panel"])],
                  foreground=[("disabled", T["muted"])], bordercolor=[("disabled", T["border"])],
                  lightcolor=[("disabled", T["border"])], darkcolor=[("disabled", T["border"])])

        button("TButton", T["panel2"], T["text"], edge, blend(T["panel2"], T["accent"], 0.18))
        button("Start.TButton", blend(T["panel"], T["green"], 0.16), T["green"], T["green"], blend(T["panel"], T["green"], 0.3))
        button("Stop.TButton", blend(T["panel"], T["red"], 0.16), T["red"], T["red"], blend(T["panel"], T["red"], 0.3))
        s.configure("TCheckbutton", background=T["bg"], foreground=T["text"], font=(FONT, 10),
                    indicatorbackground=T["panel"], indicatorforeground=T["bg"], bordercolor=edge, focuscolor=T["bg"])
        s.map("TCheckbutton", background=[("active", T["bg"])], indicatorbackground=[("selected", T["accent"])])
        s.configure("TCombobox", fieldbackground=T["panel2"], background=T["panel2"], foreground=T["text"],
                    arrowcolor=T["accent"], bordercolor=edge, lightcolor=edge, darkcolor=edge, padding=6)
        s.map("TCombobox", fieldbackground=[("readonly", T["panel2"])], foreground=[("readonly", T["text"])],
              background=[("readonly", T["panel2"])])
        s.configure("Vertical.TScrollbar", background=T["panel2"], troughcolor=T["panel"], bordercolor=T["panel"],
                    arrowcolor=T["muted"], lightcolor=T["panel2"], darkcolor=T["panel2"])
        self.option_add("*TCombobox*Listbox.background", T["panel2"])
        self.option_add("*TCombobox*Listbox.foreground", T["text"])

    def build(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        # header
        header = tk.Frame(self, bg=T["bg"])
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=(14, 8))
        tk.Frame(header, bg=T["accent"], width=4, height=42).pack(side="left", padx=(0, 12))
        titles = tk.Frame(header, bg=T["bg"])
        titles.pack(side="left")
        tk.Label(titles, text="DRIVER DROWSINESS & YAWN DETECTION", bg=T["bg"], fg=T["text"],
                 font=(HEAD, 19, "bold")).pack(anchor="w")
        tk.Label(titles, text="DEPI GRADUATION PROJECT  |  EYE CLOSURE, YAWN AND HEAD-DOWN MONITORING", bg=T["bg"],
                 fg=T["accent"], font=(FONT, 8, "bold")).pack(anchor="w")
        self.theme_btn = ttk.Button(header, text="Light theme" if self.theme == "dark" else "Dark theme",
                                    command=self.toggle_theme)
        self.theme_btn.pack(side="right")
        ttk.Button(header, text="Fullscreen (F11)", command=self.toggle_fullscreen).pack(side="right", padx=8)
        ttk.Button(header, text="Output folder", command=lambda: open_folder(OUTPUT)).pack(side="right")
        group = tk.Frame(header, bg=T["panel"], highlightthickness=1, highlightbackground=T["border"])
        group.pack(side="right", padx=(0, 4))
        self.fps_label = tk.Label(group, text="", bg=T["panel"], fg=T["muted"], font=(FONT, 9, "bold"))
        self.fps_label.pack(side="left", padx=(12, 6), pady=7)
        self.pill = tk.Label(group, text=" IDLE ", bg=T["panel2"], fg=T["muted"], font=(FONT, 9, "bold"),
                             highlightthickness=1, highlightbackground=T["border"], padx=8, pady=2)
        self.pill.pack(side="left", padx=(0, 10), pady=7)

        # main area
        main = tk.Frame(self, bg=T["bg"])
        main.grid(row=1, column=0, sticky="nsew", padx=20, pady=6)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)

        left = tk.Frame(main, bg=T["bg"])
        left.grid(row=0, column=0, sticky="nsew")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        self.banner = tk.Frame(left, bg=T["panel"], height=88, highlightthickness=1, highlightbackground=T["border"])
        self.banner.grid(row=0, column=0, sticky="ew")
        self.banner.pack_propagate(False)
        self.banner_strip = tk.Frame(self.banner, width=6, bg=T["border"])
        self.banner_strip.pack(side="left", fill="y")
        self.banner_body = tk.Frame(self.banner, bg=T["panel"])
        self.banner_body.pack(side="left", fill="both", expand=True)
        self.banner_title = tk.Label(self.banner_body, font=(HEAD, 24, "bold"), anchor="w")
        self.banner_title.pack(fill="x", padx=18, pady=(8, 0))
        self.banner_sub = tk.Label(self.banner_body, font=(FONT, 10), anchor="w")
        self.banner_sub.pack(fill="x", padx=18)
        self.calib = tk.Canvas(self.banner_body, height=5, highlightthickness=0)
        self.calib.pack(fill="x", padx=18, pady=(6, 0))

        self.video_box = tk.Frame(left, bg="black", highlightthickness=1, highlightbackground=T["border"],
                                  highlightcolor=T["border"])
        self.video_box.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        self.video = tk.Label(self.video_box, bg="black", fg=T["muted"], font=(FONT, 12), text="Camera is off - press Start")
        self.video.place(relx=0.5, rely=0.5, anchor="center")
        self.video_box.bind("<Configure>", lambda e: setattr(self, "video_size", (max(160, e.width), max(120, e.height))))

        right = tk.Frame(main, bg=T["bg"], width=410)
        right.grid(row=0, column=1, sticky="ns", padx=(16, 0))
        right.grid_propagate(False)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(5, weight=1)
        grid = tk.Frame(right, bg=T["bg"])
        grid.grid(row=0, column=0, sticky="ew")
        grid.columnconfigure(0, weight=1, uniform="cards")
        grid.columnconfigure(1, weight=1, uniform="cards")
        self.cards = {}
        for i, (key, title) in enumerate([("eye", "EYE MODEL"), ("yawn", "YAWN MODEL"), ("head", "HEAD PITCH"),
                                          ("face", "FACE"), ("alerts", "ALERTS"), ("yawns", "YAWNS"),
                                          ("blink", "BLINKS / MIN"), ("time", "SESSION")]):
            card = Card(grid, title)
            card.grid(row=i // 2, column=i % 2, sticky="nsew", padx=(0 if i % 2 == 0 else 4, 4 if i % 2 == 0 else 0), pady=4)
            self.cards[key] = card

        legend = tk.Frame(right, bg=T["bg"])
        legend.grid(row=1, column=0, sticky="ew", pady=(6, 3))
        tk.Label(legend, text="PROBABILITIES - LAST 60 S", bg=T["bg"], fg=T["muted"], font=(FONT, 8, "bold")).pack(side="left")
        for text, color in (("yawn", T["yawn"]), ("eye", T["eye"])):
            tk.Label(legend, text=text, bg=T["bg"], fg=color, font=(FONT, 8, "bold")).pack(side="right", padx=(8, 0))
            tk.Frame(legend, bg=color, width=9, height=9).pack(side="right")
        self.chart = tk.Canvas(right, height=118, bg=T["panel"], highlightthickness=1, highlightbackground=T["border"])
        self.chart.grid(row=2, column=0, sticky="ew")
        tk.Label(right, text="dashed line = alert limit of each model", bg=T["bg"], fg=T["muted"],
                 font=(FONT, 8)).grid(row=3, column=0, sticky="w", pady=(1, 0))

        tk.Label(right, text="EVENT LOG", bg=T["bg"], fg=T["muted"], font=(FONT, 8, "bold")).grid(
            row=4, column=0, sticky="w", pady=(4, 3))
        log_box = tk.Frame(right, bg=T["panel"], highlightthickness=1, highlightbackground=T["border"])
        log_box.grid(row=5, column=0, sticky="nsew")
        self.log = tk.Text(log_box, bg=T["panel"], fg=T["text"], bd=0, highlightthickness=0, height=4, wrap="word",
                           font=(FONT, 10), state="disabled", padx=10, pady=8, spacing1=3)
        scroll = ttk.Scrollbar(log_box, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)
        self.log.tag_configure("alertbg", background=blend(T["panel"], T["red"], 0.28))
        for kind in ("CALIBRATING", "MONITORING", "YAWN", "SLEEP", "HEAD DOWN", "info", "error"):
            self.log.tag_configure(kind, foreground=log_color(kind))
        self.log.tag_configure("time", foreground=T["muted"])

        # controls
        bar = tk.Frame(self, bg=T["bg"])
        bar.grid(row=2, column=0, sticky="ew", padx=20, pady=(8, 16))
        self.start_btn = ttk.Button(bar, text="Start", style="Start.TButton", command=self.toggle)
        self.start_btn.pack(side="left")
        self.recal_btn = ttk.Button(bar, text="Recalibrate (R)", command=self.recalibrate)
        self.recal_btn.pack(side="left", padx=(8, 0))
        self.snap_btn = ttk.Button(bar, text="Snapshot (S)", command=self.snapshot)
        self.snap_btn.pack(side="left", padx=(8, 0))
        self.reset_btn = ttk.Button(bar, text="Reset counters", command=self.reset_counters)
        self.reset_btn.pack(side="left", padx=(8, 0))
        self.sound_var = tk.BooleanVar(value=self.sound_on.is_set())
        ttk.Checkbutton(bar, text="Alert sound", variable=self.sound_var, command=self.toggle_sound).pack(side="left", padx=(18, 0))
        self.auto_var = tk.BooleanVar(value=self.auto_capture.is_set())
        ttk.Checkbutton(bar, text="Auto-snapshot", variable=self.auto_var, command=self.toggle_auto).pack(side="left", padx=(14, 0))
        self.details_var = tk.BooleanVar(value=self.details.is_set())
        ttk.Checkbutton(bar, text="Face details", variable=self.details_var, command=self.toggle_details).pack(side="left", padx=(14, 0))
        self.source_var = tk.StringVar(value=self.source_text)
        self.source_box = ttk.Combobox(bar, textvariable=self.source_var, state="readonly", width=24, values=self.source_values)
        self.source_box.pack(side="right")
        self.source_box.bind("<<ComboboxSelected>>", self.source_changed)
        tk.Label(bar, text="Source", bg=T["bg"], fg=T["muted"], font=(FONT, 10)).pack(side="right", padx=(0, 6))

    def set_card(self, key, value, sub=" ", color=None, flag=False):
        self.cards[key].set(value, sub, color, flag)

    def restore(self):
        """Put the dynamic parts back after a rebuild (theme change)."""
        running = self.engine is not None
        self.apply_running(running)
        for entry in self.log_entries:
            self.write_log(*entry)
        s = self.last_snapshot
        if running and s:
            self.show(s, redraw_video=False)
        else:
            self.set_banner(self.state_name if running else "OFF")
        if self.photo is not None and running:
            self.video.configure(image=self.photo, text="")

    def apply_running(self, running):
        on = running and not self.stopping
        self.start_btn.configure(text="Stop" if running else "Start", style="Stop.TButton" if running else "Start.TButton",
                                 state="disabled" if self.stopping else "normal")
        for button in (self.recal_btn, self.snap_btn, self.reset_btn):
            button.configure(state="normal" if on else "disabled")
        self.source_box.configure(state="disabled" if running else "readonly")
        if running:
            self.pill.configure(text=" LIVE ", bg=blend(T["panel"], T["green"], 0.2), fg=T["green"],
                                highlightbackground=T["green"])
        else:
            self.pill.configure(text=" IDLE ", bg=T["panel2"], fg=T["muted"], highlightbackground=T["border"])

    # ---- controls
    def toggle_theme(self):
        self.theme = "light" if self.theme == "dark" else "dark"
        T.update(THEMES[self.theme])
        self.build_all()

    def toggle_fullscreen(self, value=None):
        self.fullscreen = (not self.fullscreen) if value is None else value
        self.attributes("-fullscreen", self.fullscreen)

    def source_changed(self, _event=None):
        if self.source_var.get() == "Video file...":
            path = filedialog.askopenfilename(title="Choose a video", filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("All files", "*.*")])
            if not path:
                self.source_var.set(self.previous_source)
                return
            self.video_path = path
            name = f"Video: {Path(path).name}"
            self.source_values = [v for v in self.source_values if not v.startswith("Video: ")]
            self.source_values = self.source_values[:-1] + [name] + self.source_values[-1:]
            self.source_box["values"] = self.source_values
            self.source_var.set(name)
        self.previous_source = self.source_text = self.source_var.get()

    def current_source(self):
        choice = self.source_var.get()
        if choice.startswith("Video: ") and self.video_path:
            return self.video_path
        return int(choice.split()[-1]) if choice.startswith("Camera") else 0

    def toggle(self):
        if self.engine is None:
            self.start()
        elif not self.stopping:
            self.stop()

    def start(self):
        self.hist.clear()
        self.thresholds = (None, None)
        self.last_snapshot = None
        self.log_entries = []
        self.clear_log()
        self.engine = Engine(self.current_source(), self.sound_on, self.auto_capture, lambda: self.video_size, self.details)
        self.engine.start()
        self.stopping = False
        self.set_banner("STARTING")
        self.apply_running(True)
        self.video.configure(text="Starting...")

    def stop(self):
        if self.engine:
            self.stopping = True
            self.engine.stop()
            self.apply_running(True)

    def finished(self):
        """The worker thread has ended (stopped, error or end of video)."""
        self.engine, self.stopping, self.photo, self.last_snapshot = None, False, None, None
        self.video.configure(image="", text="Camera is off - press Start")
        self.set_banner("OFF")
        self.apply_running(False)
        self.fps_label.configure(text="")

    def recalibrate(self):
        if self.engine and not self.stopping:
            self.engine.commands.put("recalibrate")

    def snapshot(self):
        if self.engine and not self.stopping:
            self.engine.commands.put("snapshot")

    def reset_counters(self):
        if self.engine and not self.stopping:
            self.engine.commands.put("reset")
            self.set_card("alerts", "0", "sleep / head down")
            self.set_card("yawns", "0", "no alert")

    def toggle_sound(self):
        (self.sound_on.set if self.sound_var.get() else self.sound_on.clear)()

    def toggle_details(self):
        (self.details.set if self.details_var.get() else self.details.clear)()

    def toggle_auto(self):
        (self.auto_capture.set if self.auto_var.get() else self.auto_capture.clear)()

    def on_close(self):
        if self.engine:
            self.engine.stop()
            self.engine.join(timeout=1.5)
        self.destroy()

    # ---- rendering
    def set_banner(self, state, sub=None, flash=False):
        title, default_sub, key = BANNERS[state]
        color = T[key] if key else None
        if color:
            tint = blend(T["panel"], color, 0.30 if flash else 0.16)
            accent, title_fg, sub_fg = color, color, (T["orange"] if state in ALERT_STATES else T["muted"])
        else:
            tint, accent, title_fg, sub_fg = T["panel"], T["border"], T["text"], T["muted"]
        self.state_name = state
        for widget in (self.banner, self.banner_body, self.banner_title, self.banner_sub, self.calib):
            widget.configure(bg=tint)
        self.banner_strip.configure(bg=accent)
        self.banner_title.configure(text=title, fg=title_fg)
        self.banner_sub.configure(text=sub or default_sub, fg=sub_fg)
        if state != "CALIBRATING":
            self.calib.delete("all")

    def draw_progress(self, fraction):
        self.calib.delete("all")
        width = self.calib.winfo_width()
        self.calib.create_rectangle(0, 0, width, 5, fill=blend(self.calib["bg"], T["blue"], 0.3), width=0)
        self.calib.create_rectangle(0, 0, width * fraction, 5, fill=T["blue"], width=0)

    def clear_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def write_log(self, stamp, kind, text, extra=""):
        alert = kind in ALERT_STATES
        self.log.configure(state="normal")
        self.log.insert("end", f"{stamp}  ", ("time", "alertbg") if alert else "time")
        self.log.insert("end", text + (f"\n{' ' * 10}{extra}" if extra else "") + "\n", (kind, "alertbg") if alert else kind)
        if int(self.log.index("end-1c").split(".")[0]) > 300:
            self.log.delete("1.0", "50.0")
        self.log.configure(state="disabled")
        self.log.see("end")

    def add_log(self, stamp, kind, text, extra=""):
        self.log_entries = (self.log_entries + [(stamp, kind, text, extra)])[-200:]
        self.write_log(stamp, kind, text, extra)

    def poll(self):
        engine = self.engine
        if engine:
            while True:
                try:
                    stamp, kind, text, extra = engine.events.get_nowait()
                except queue.Empty:
                    break
                if kind == "stopped":
                    self.finished()
                    engine = None
                    break
                self.add_log(stamp, kind, text or LOG_TEXT.get(kind, kind), extra)
                if kind == "error":
                    self.set_banner("OFF", sub=text)
                    messagebox.showerror("Drowsiness detection", text)
            if engine:
                snap = None
                while True:
                    try:
                        snap = engine.snapshots.get_nowait()
                    except queue.Empty:
                        break
                if snap and not self.stopping:
                    self.show(snap)
        self.after(15, self.poll)

    def show(self, s, redraw_video=True):
        if redraw_video:
            self.photo = tk.PhotoImage(data=s["ppm"])
            self.video.configure(image=self.photo, text="")
        state = s["state"]
        flash = state in ALERT_STATES and int(time.time() * 2.5) % 2 == 1
        self.set_banner(state, sub=s["why"] if state == "YAWN" and s["why"] else None, flash=flash)
        if state == "CALIBRATING":
            self.draw_progress(s["progress"])

        self.thresholds = (s["eye_thr"], s["yawn_thr"])
        eye, yawn, head = s["eye_p"], s["yawn_p"], s["head"]
        hot = lambda on, color: color if on else None
        self.set_card("eye", "-" if eye != eye else f"{eye:.2f}", f"limit {s['eye_thr']:.2f}", hot(eye == eye and eye >= s["eye_thr"], T["eye"]), True)
        self.set_card("yawn", "-" if yawn != yawn else f"{yawn:.2f}", f"limit {s['yawn_thr']:.2f}", hot(yawn == yawn and yawn >= s["yawn_thr"], T["yawn"]), True)
        self.set_card("head", "-" if head != head else f"{head:+.0f}\u00b0", f"alert at \u00b1{lc.HEAD_DEG:.0f}\u00b0", hot(head == head and abs(head) >= lc.HEAD_DEG, T["eye"]), True)
        self.set_card("face", "Detected" if s["face"] else "Lost", "driver in view" if s["face"] else "no face found", T["green"] if s["face"] else T["eye"], True)
        self.set_card("alerts", str(s["alerts"]), "sleep / head down", hot(s["alerts"], T["eye"]), True)
        self.set_card("yawns", str(s["yawns"]), "no alert", hot(s["yawns"], T["yawn"]), True)
        rate = s["blink_rate"]
        self.set_card("blink", "-" if rate is None else f"{rate:.0f}", "estimate" if rate is not None else "measuring...")
        minutes, seconds = divmod(int(s["elapsed"]), 60)
        self.set_card("time", f"{minutes:02d}:{seconds:02d}", "since start")
        self.fps_label.configure(text=f"{s['fps']:.0f} FPS")
        self.last_snapshot = s

    def chart_tick(self):
        if self.engine and self.last_snapshot and not self.stopping:
            self.hist.append((self.last_snapshot["eye_p"], self.last_snapshot["yawn_p"]))
        self.draw_chart()
        self.after(250, self.chart_tick)

    def draw_chart(self):
        c = self.chart
        c.delete("all")
        width, height, left, pad = c.winfo_width(), c.winfo_height(), 30, 10
        if width < 60:
            return

        def y_of(p):
            return height - pad - p * (height - 2 * pad)

        for level in (0, 0.5, 1):
            c.create_line(left, y_of(level), width - 6, y_of(level), fill=T["border"])
            c.create_text(left - 6, y_of(level), anchor="e", text=f"{level:g}", fill=T["muted"], font=(FONT, 8))
        step = (width - left - 6) / HIST_LEN
        n = len(self.hist)
        series = []
        for index, color, thr in ((0, T["eye"], self.thresholds[0]), (1, T["yawn"], self.thresholds[1])):
            runs, run = [], []
            for i, pair in enumerate(self.hist):
                value = pair[index]
                if value != value:        # NaN breaks the line
                    if len(run) >= 4:
                        runs.append(run)
                    run = []
                    continue
                run += [width - 6 - (n - 1 - i) * step, y_of(min(max(value, 0.0), 1.0))]
            if len(run) >= 4:
                runs.append(run)
            series.append((color, thr, runs))
        for color, _thr, runs in series:  # soft fill under each line
            for run in runs:
                c.create_polygon(run + [run[-2], y_of(0), run[0], y_of(0)], fill=blend(T["panel"], color, 0.16), outline="")
        for color, thr, runs in series:
            if thr is not None:
                c.create_line(left, y_of(thr), width - 6, y_of(thr), fill=color, dash=(4, 4))
            for run in runs:
                c.create_line(*run, fill=color, width=2, smooth=True)
            if runs:
                x, y = runs[-1][-2], runs[-1][-1]
                c.create_oval(x - 3, y - 3, x + 3, y + 3, fill=color, outline="")

def main():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    App().mainloop()


if __name__ == "__main__":
    main()
