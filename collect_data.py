
import cv2
import mediapipe as mp
import csv
import os
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"
CSV_FILE = "gesture_data.csv"

LETTERS = set("abcdefghijklmnopqrstuvwxyz")

FEATURE_NAMES = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ("x", "y", "z")
]

HEADERS = ["label"] + FEATURE_NAMES


def extract_features(hand):
    # Make the wrist the reference point.
    wrist = hand[0]

    points = [
        [
            landmark.x - wrist.x,
            landmark.y - wrist.y,
            landmark.z - wrist.z
        ]
        for landmark in hand
    ]

    # Normalize the size of the hand.
    scale = max(
        max(abs(p[0]), abs(p[1]))
        for p in points
    )

    if scale < 1e-6:
        return None

    features = []
    for point in points:
        features.extend([
            point[0] / scale,
            point[1] / scale,
            point[2] / scale
        ])

    return features


# Create the CSV header if the file is empty.
if not os.path.exists(CSV_FILE) or os.path.getsize(CSV_FILE) == 0:
    with open(CSV_FILE, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(HEADERS)

# Count previously collected samples.
counts = {letter: 0 for letter in LETTERS}

with open(CSV_FILE, newline="") as file:
    for row in csv.DictReader(file):
        label = row.get("label", "").lower()
        if label in counts:
            counts[label] += 1

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

active_label = None
frame_number = 0
saved_this_session = 0

print("Press a-z to collect that letter.")
print("Press SPACE to pause/resume.")
print("Press Q to quit.")

try:
    with vision.HandLandmarker.create_from_options(options) as detector:
        with open(CSV_FILE, "a", newline="") as file:
            writer = csv.writer(file)

            while True:
                success, frame = camera.read()

                if not success:
                    print("Could not read webcam frame.")
                    break

                frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = frame_number * 33
                frame_number += 1

                result = detector.detect_for_video(
                    image, timestamp
                )

                features = None

                if result.hand_landmarks:
                    hand = result.hand_landmarks[0]
                    features = extract_features(hand)

                    for point in hand:
                        x = int(point.x * frame.shape[1])
                        y = int(point.y * frame.shape[0])
                        cv2.circle(
                            frame, (x, y), 5, (0, 255, 0), -1
                        )

                # Save one sample every five frames.
                if (
                    active_label is not None
                    and features is not None
                    and frame_number % 5 == 0
                ):
                    writer.writerow([active_label] + features)
                    file.flush()

                    counts[active_label] += 1
                    saved_this_session += 1

                label_text = (
                    f"Collecting: {active_label.upper()}"
                    if active_label else "PAUSED - press a letter"
                )

                cv2.putText(
                    frame, label_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0), 2
                )

                cv2.putText(
                    frame,
                    f"Samples for this letter: "
                    f"{counts.get(active_label, 0) if active_label else 0}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 0), 2
                )

                cv2.putText(
                    frame, "A-Z: select | SPACE: pause | Q: quit",
                    (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2
                )

                cv2.imshow("ASL Data Collection", frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break
                elif key == ord(" "):
                    active_label = None
                elif key in range(ord("a"), ord("z") + 1):
                    active_label = chr(key)

finally:
    camera.release()
    cv2.destroyAllWindows()

print("\nData collection finished.")
print("Samples saved in:", CSV_FILE)
print("Samples collected this session:", saved_this_session)

for letter in sorted(counts):
    print(f"{letter.upper()}: {counts[letter]}")
