# Drowsiness and Yawn Detection - GUI

A desktop window around the existing live demo. It does not duplicate any detection logic:
it imports `Live`, `numbers()`, `beep()` and the settings from `src/live_camera.py`.
Nothing in `src/` is changed.

## Run

From the repository root (or from anywhere, it changes into the repo by itself):

```
pip install -r requirements.txt
python gui/drowsiness_gui.py
```

Tkinter comes with the normal Python installer on Windows and macOS (no extra package).
On Linux: `sudo apt install python3-tk`.

## What you get

- Live video that resizes with the window, with a camera-style HUD frame, the face box and (checkbox "Face details")
  eye boxes with an EYES: OPEN / CLOSED tag and landmark dots
- Status banner: Calibrating (with progress bar), Monitoring, Yawn detected, SLEEP ALERT, HEAD DOWN ALERT
- Live cards: eye-model and yawn-model probability (with their alert limits), head pitch, face found/lost,
  alerts, yawns, blink rate (estimate, display only) and session time
- Chart of the last 60 seconds with both alert limits as dashed lines
- Event log with timestamps
- Buttons: Start / Stop, Recalibrate (`R`), Snapshot (`S`), Reset counters, Alert sound, Auto-snapshot on alert, Face details
- Source: Camera 0 / 1 / 2, or "Video file..." to replay a recorded video in real time
- Neon-style dark theme (plus a light theme), fullscreen (`F11`, `Esc` to leave), `Q` to quit

## Output

Everything the GUI saves goes to `gui/output/` (ignored by git):

- `captures/` - snapshots (manual or automatic on alert)
- `logs/session_<time>.csv` - one row per second plus one row for every state change
  (time, state, eye/yawn model probability, head pitch, blink rate, alert and yawn counts, yawn reason)

The "Output folder" button (top right) opens it.

## Notes

- Calibration takes about 10 seconds: look at the camera with eyes open and mouth closed.
- The alert logic is the one in `src/` (it uses the average of both eyes), the GUI only displays it.
- The blink rate is a rough estimate computed in the GUI. It never affects the alerts.
- If `models/face_landmarker.task` is missing it is downloaded once, like `live_camera.py` does.
