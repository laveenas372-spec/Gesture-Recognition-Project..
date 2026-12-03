# Hand Gesture Recognition Simulation (Python)

A beginner-friendly, real-time hand gesture recognition project using a webcam,
OpenCV, and MediaPipe. It detects hand landmarks and classifies common static
gestures. The detected gesture is displayed live on the camera window.

## Features

- Live webcam input
- Hand landmark detection and drawing
- Gesture classification:
  - Open palm
  - Fist
  - Peace sign
  - One finger
  - Three fingers
  - Four fingers
  - Thumbs up
  - OK sign
- Small rolling window to reduce flickering
- FPS and hand-detection status display

## Libraries used

- **OpenCV (`opencv-python`)** — webcam access, image processing, and display.
- **MediaPipe** — detects 21 hand landmarks.
- **math, time, collections** — Python standard libraries used for calculations,
  FPS measurement, and prediction smoothing.

## Requirements

Recommended: Python 3.10 or 3.11.

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the project

```bash
python main.py
```

Allow camera access if your operating system asks for permission. Keep your hand
inside the camera frame with good lighting. Press **Q** or **Esc** to close.

## How it works

1. OpenCV captures a frame from the webcam.
2. The frame is mirrored and converted from BGR to RGB.
3. MediaPipe detects the hand and returns 21 landmark points.
4. The program checks whether fingertips are above their finger joints.
5. A set of simple rules maps the finger positions to a gesture label.
6. A short rolling history smooths the output to reduce rapid label changes.
7. OpenCV draws the landmarks and shows the recognized gesture.

## Project structure

```text
gesture_recognition_simulation/
├── main.py
├── requirements.txt
├── README.md
└── run.bat
```

## Troubleshooting

- **Camera not opening:** close other apps using the camera. If you have multiple
  cameras, change `CAMERA_INDEX = 0` in `main.py` to `1`.
- **MediaPipe installation issue:** use Python 3.10 or 3.11 in a 64-bit
  environment, then reinstall the packages.
- **Gesture labels fluctuate:** improve lighting, keep the full hand visible,
  and hold a gesture steady for a moment.
- **Thumb direction seems incorrect:** camera orientation and handedness can
  affect thumb rules; this project is a simple educational prototype.

## Limitations and future improvements

This is a rule-based educational simulation, not a trained machine-learning
classifier. Finger-angle calculations and hand rotation can affect accuracy.
Possible upgrades include collecting gesture samples, training a classifier,
supporting two hands, adding custom gestures, and controlling slides or media
with recognized gestures.
