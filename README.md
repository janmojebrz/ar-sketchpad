# AR Sketchpad

Draw a shape in the air with your index finger. Open your palm to turn the outline into a 3D object, then move your hand to rotate and resize it over the webcam feed.

## Controls

| Gesture | Action |
| --- | --- |
| Point | Trace an outline. Draw at least 15 points before switching modes. |
| Open palm | Finish the outline. Move sideways or vertically to rotate it, and move closer or farther away to change its size. |
| Closed fist | Clear the drawing and start again. |
| Q | Quit with the camera window focused. |

The tracker waits for five consecutive frames of the same gesture before switching modes. If the drawing does not respond, hold your hand steady in view for a moment.

## Run locally

Use a desktop with a webcam and Python 3.11. This project uses the legacy MediaPipe Hands API. The commands below select a compatible release and install OpenCV with desktop window support.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy<2" "opencv-contrib-python==4.11.0.86" "mediapipe==0.10.21"
python main.py
```

On Windows, create the environment with `py -3.11 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. Allow camera access when prompted. If the camera fails to open, check that another app is not using it and that the default camera index in [main.py](main.py) matches your device.

## How it works

[Hand tracking](hand_tracker.py) identifies the fingertip, gesture and apparent hand size. [The drawing module](shape_drawer.py) smooths the path. [The 3D renderer](shape3d.py) gives the outline depth and projects the rotated vertices back onto the camera image. Hand size relative to the first open palm controls scale.
