import argparse
import csv
import json
from pathlib import Path

parser = argparse.ArgumentParser(description="Align DMD eye annotations to decoded frames.")
parser.add_argument("annotation", type=Path)
parser.add_argument("--frames", type=int, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--include-yawns", action="store_true", help="Add a yawn_type column")
args = parser.parse_args()
if args.frames < 1:
    parser.error("--frames must be positive")

with args.annotation.open() as source:
    annotation = json.load(source)["openlabel"]

eye_states = [""] * args.frames
blink_frames = [False] * args.frames
yawn_types = [""] * args.frames
out_of_range = set()
yawn_labels = {
    "yawning/Yawning with hand": "with_hand",
    "yawning/Yawning without hand": "without_hand",
}

for action in annotation["actions"].values():
    label = action["type"]
    is_eye_state = label in {
        "eyes_state/open", "eyes_state/close",
        "eyes_state/opening", "eyes_state/closing",
    }
    if args.include_yawns and label == "eyes_state/undefined":
        is_eye_state = True
    yawn_type = yawn_labels.get(label) if args.include_yawns else None
    if not is_eye_state and label != "blinks/blinking" and yawn_type is None:
        continue

    for interval in action["frame_intervals"]:
        for frame in range(interval["frame_start"], interval["frame_end"] + 1):
            if not 0 <= frame < args.frames:
                out_of_range.add(frame)
                continue
            if is_eye_state:
                state = label.split("/")[1]
                if eye_states[frame] and eye_states[frame] != state:
                    raise ValueError(f"Conflicting eye-state labels at frame {frame}")
                eye_states[frame] = state
            elif yawn_type is not None:
                if yawn_types[frame] and yawn_types[frame] != yawn_type:
                    raise ValueError(f"Conflicting yawn labels at frame {frame}")
                yawn_types[frame] = yawn_type
            else:
                blink_frames[frame] = True

with args.output.open("x", newline="") as destination:
    writer = csv.writer(destination)
    header = ["frame_number", "eye_state", "is_blink"]
    if args.include_yawns:
        header.append("yawn_type")
    writer.writerow(header)
    for frame, (state, blink) in enumerate(zip(eye_states, blink_frames)):
        row = [frame, state, int(blink)]
        if args.include_yawns:
            row.append(yawn_types[frame])
        writer.writerow(row)

print(f"Wrote {args.frames} rows to {args.output}")
print(f"Selected annotation indices outside video: {sorted(out_of_range)}")
