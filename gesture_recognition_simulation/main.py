"""
Hand Gesture Recognition - Reference Chart Upgrade
--------------------------------------------------
- Tracks up to two hands with MediaPipe.
- Displays the two user-provided sign reference charts.
- Lets the user practise words from the charts.
- Saves labelled 2-hand landmark samples to CSV for later ML training.

IMPORTANT:
The reference pictures are learning aids, not machine-readable training data.
This program does NOT claim to recognise every pictured sign. Many signs depend
on movement, orientation, facial expression, or two-hand interaction. Use the
sample collector to build a labelled dataset before training a classifier.
"""

import csv
import os
import time
from collections import deque, Counter

import cv2
import mediapipe as mp
import numpy as np

# --------------------------- SETTINGS ---------------------------------

CAMERA_INDEX = 0
MAX_HANDS = 2
SAMPLE_FILE = "gesture_samples.csv"
ASSET_DIR = "assets"
REFERENCE_IMAGES = [
    os.path.join(ASSET_DIR, "sign_reference_chart_1.jpg"),
    os.path.join(ASSET_DIR, "sign_reference_chart_2.jpg"),
]

# Terms transcribed from the two supplied reference charts.
CHART_1_WORDS = [
    "Yes", "No", "Toilet", "Go", "Eat", "Drink",
    "Stop", "All Done", "Sit", "Open", "Less", "More",
    "Thank You", "Water", "Mom", "Dad", "Please", "Sorry",
    "Help", "Question", "Show Me", "Welcome", "I Love You", "Clean",
]
CHART_2_WORDS = [
    "Drink", "Eat", "Climb", "Run",
    "Fall", "Give", "Push", "Cry",
    "Sleep", "Sit Down", "Kick", "Wait",
    "Walk", "Wash", "Look", "Jump",
]
PRACTICE_WORDS = list(dict.fromkeys(CHART_1_WORDS + CHART_2_WORDS))

# Landmark feature layout: 2 hands x 21 landmarks x (x,y,z) = 126 values.
FEATURE_COUNT = 2 * 21 * 3


# --------------------------- HELPERS -----------------------------------

def ensure_sample_file():
    """Create the CSV header if the dataset file does not exist."""
    if not os.path.exists(SAMPLE_FILE):
        with open(SAMPLE_FILE, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["label"] + [f"f{i}" for i in range(FEATURE_COUNT)])


def hand_features(results):
    """
    Return a fixed-size feature vector for up to two hands.
    Each hand is normalised relative to its wrist (landmark 0), making the
    sample less dependent on where the hand appears in the camera frame.
    Hands are ordered by handedness when available.
    """
    slots = {"Left": None, "Right": None}
    if results.multi_hand_landmarks:
        for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
            side = "Unknown"
            if results.multi_handedness and i < len(results.multi_handedness):
                side = results.multi_handedness[i].classification[0].label
            coords = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
                dtype=np.float32
            )
            coords -= coords[0]  # wrist-relative coordinates
            if side in slots and slots[side] is None:
                slots[side] = coords.flatten()
            elif slots["Left"] is None:
                slots["Left"] = coords.flatten()
            elif slots["Right"] is None:
                slots["Right"] = coords.flatten()

    values = []
    for side in ("Left", "Right"):
        if slots[side] is None:
            values.extend([0.0] * 63)
        else:
            values.extend(slots[side].tolist())
    return values


def finger_states(hand_landmarks):
    """
    Approximate extended fingers for a front-facing hand.
    This is a simple heuristic, not a full sign-language recogniser.
    """
    lm = hand_landmarks.landmark
    # For index, middle, ring, little: fingertip y is above its PIP joint.
    extended = [
        lm[8].y < lm[6].y,
        lm[12].y < lm[10].y,
        lm[16].y < lm[14].y,
        lm[20].y < lm[18].y,
    ]
    # Thumb extension is approximated by distance from index MCP.
    thumb_extended = abs(lm[4].x - lm[2].x) > abs(lm[3].x - lm[2].x) * 1.25
    return extended, thumb_extended


def basic_gesture_name(results):
    """Recognise a few simple static shapes; return a label or TRACKING."""
    if not results.multi_hand_landmarks:
        return "NO HAND"

    if len(results.multi_hand_landmarks) >= 2:
        return "TWO HANDS DETECTED"

    fingers, thumb = finger_states(results.multi_hand_landmarks[0])
    count = sum(fingers)

    if thumb and count == 0:
        return "THUMBS-UP-LIKE"
    if count == 0 and not thumb:
        return "FIST-LIKE"
    if count == 4 and thumb:
        return "OPEN-PALM-LIKE"
    if fingers[0] and fingers[1] and not fingers[2] and not fingers[3]:
        return "TWO-FINGER / PEACE-LIKE"
    if fingers[0] and not any(fingers[1:]):
        return "ONE-FINGER-LIKE"
    if count == 3:
        return "THREE-FINGERS-LIKE"
    if count == 4:
        return "FOUR-FINGERS-LIKE"
    return "HAND TRACKED - PRACTISE A SIGN"


def load_reference(index):
    path = REFERENCE_IMAGES[index]
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(
            f"Reference image not found: {path}\n"
            "Keep the assets folder beside main.py."
        )
    return image


def fit_image(image, width, height):
    """Resize an image to fit a panel while preserving its aspect ratio."""
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h))
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x = (width - new_w) // 2
    y = (height - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas


def save_sample(label, features):
    ensure_sample_file()
    with open(SAMPLE_FILE, "a", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow([label] + [f"{v:.7f}" for v in features])


# --------------------------- MAIN --------------------------------------

def main():
    ensure_sample_file()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("ERROR: Webcam could not be opened. Check CAMERA_INDEX or webcam access.")
        return

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    chart_index = 0
    word_index = 0
    show_chart = True
    collecting = False
    last_save_time = 0.0
    save_interval = 0.35
    recent_labels = deque(maxlen=7)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=MAX_HANDS,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:

        while True:
            success, frame = cap.read()
            if not success:
                print("ERROR: Could not read from webcam.")
                break

            # Mirror the camera for a natural practice view.
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )

            detected = basic_gesture_name(results)
            recent_labels.append(detected)
            stable_label = Counter(recent_labels).most_common(1)[0][0]

            current_word = PRACTICE_WORDS[word_index]
            features = hand_features(results)

            # Interface text
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 145), (25, 25, 25), -1)
            cv2.putText(frame, f"Basic detection: {stable_label}", (15, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 255, 150), 2)
            cv2.putText(frame, f"Practice sign: {current_word}", (15, 67),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 220, 80), 2)
            mode = "ON - collecting samples" if collecting else "OFF"
            cv2.putText(frame, f"Sample collection: {mode}", (15, 102),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 230, 230), 2)
            cv2.putText(frame, "Keys: 1/2 charts | N next | B previous | S save | T auto-save | C chart | Q quit",
                        (15, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 220, 220), 1)

            if collecting and results.multi_hand_landmarks:
                now = time.time()
                if now - last_save_time >= save_interval:
                    save_sample(current_word, features)
                    last_save_time = now

            if show_chart:
                try:
                    chart = load_reference(chart_index)
                    panel = fit_image(chart, 360, 500)
                    cv2.imshow("Sign Reference Chart", panel)
                except FileNotFoundError as error:
                    print(error)
                    show_chart = False
            else:
                blank = np.zeros((500, 360, 3), dtype=np.uint8)
                cv2.putText(blank, "Reference hidden", (65, 245),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2)
                cv2.imshow("Sign Reference Chart", blank)

            cv2.imshow("Two-Hand Gesture Recognition", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break
            elif key == ord("1"):
                chart_index = 0
                show_chart = True
            elif key == ord("2"):
                chart_index = 1
                show_chart = True
            elif key == ord("c"):
                show_chart = not show_chart
            elif key == ord("n"):
                word_index = (word_index + 1) % len(PRACTICE_WORDS)
            elif key == ord("b"):
                word_index = (word_index - 1) % len(PRACTICE_WORDS)
            elif key == ord("s"):
                if results.multi_hand_landmarks:
                    save_sample(current_word, features)
                    print(f"Saved one sample for: {current_word}")
                else:
                    print("Show at least one hand before saving a sample.")
            elif key == ord("t"):
                collecting = not collecting
                print("Automatic sample collection:", "ON" if collecting else "OFF")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
