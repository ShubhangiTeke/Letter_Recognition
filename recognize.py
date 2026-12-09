
import cv2
import mediapipe as mp
import joblib

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"
CLASSIFIER_PATH = "letter_model.pkl"

saved_model = joblib.load(CLASSIFIER_PATH)
model = saved_model["model"]

def extract_features(hand):
    wrist = hand[0]

    points = [
        [
            landmark.x - wrist.x,
            landmark.y - wrist.y,
            landmark.z - wrist.z
        ]
        for landmark in hand
    ]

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


options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

camera = cv2.VideoCapture(0)
frame_number = 0

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

try:
    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            success, frame = camera.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            result = detector.detect_for_video(
                image, frame_number * 33
            )
            frame_number += 1

            prediction_text = "Show an ASL hand sign"

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]

                for point in hand:
                    x = int(point.x * frame.shape[1])
                    y = int(point.y * frame.shape[0])
                    cv2.circle(
                        frame, (x, y), 5, (0, 255, 0), -1
                    )

                features = extract_features(hand)

                if features is not None:
                    probabilities = model.predict_proba([features])[0]
                    best_index = probabilities.argmax()
                    letter = model.classes_[best_index]
                    confidence = probabilities[best_index]

                    prediction_text = (
                        f"Letter: {letter} "
                        f"({confidence * 100:.1f}%)"
                    )

            cv2.putText(
                frame, prediction_text, (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 255, 0), 2
            )

            cv2.putText(
                frame, "Press Q to quit", (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 2
            )

            cv2.imshow("ASL Letter Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()
