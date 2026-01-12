# Gesture-Controlled System Volume

A real-time Computer Vision application that allows you to control your Windows system volume using hand gestures. Built with **MediaPipe**, **OpenCV**, and **Pycaw**.

## Key Features
* **Grab-and-Slide Logic:** This uses a "pinch-to-grab" state machine. Volume only changes when you actively "hold" the virtual knob.
* **Dynamic HUD:** Real-time horizontal volume bar and percentage display overlaid on the camera feed.
* **Smoothing Algorithm:** Implements a low-pass filter to prevent volume jitter caused by sensor noise.
* **Modular Architecture:** Logic is encapsulated in a `HandDetector` class, making it easy to configure or integrate.

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/KyrianSalas/gesture-control-cv.git](https://github.com/KyrianSalas/gesture-control-cv.git)
   cd gesture-control-cv

2. **Set up a virtual environment:**
    ```bash
    python -m venv venv
    # On Windows:
    .\venv\Scripts\activate

3. **Install dependencies:**
    ```bash
    pip install -r requirements.txt

4. **Model Setup:**
    Ensure `hand_landmarker.task` is in the root directory.

## How to use
1. **Run the script:** ```bash python main.py
2. **Hover:** Move your hand in frame. A **Red circle** shows the hover state.
3. **Grab:** Pinch your thumb and index finger together. The UI turns **Green**.
4. **Adjust:** While pinching, move your hand **Up** to increase volume or **Down** to decrease.
5. **Lock:** Release the pinch to set the volume at that level.
6. Press **'q'** to quit.

## Technical Overview

The system calculates the vertical displacement ($\Delta Y$) of the hand's knuckle (Landmark 9) relative to the point where the pinch gesture started. This displacement is then mapped to the system's master volume scalar:

$$
Volume_{new} = Volume_{start} + \frac{Y_{start} - Y_{current}}{Sensitivity}
$$

The `HandDetector` class handles the conversion from MediaPipe's normalised coordinates to pixel space and manages the state machine for the "grabbing" mechanic.

## Project Structure

* `main.py`: Entry point and webcam loop.
* `hand_detector.py`: Core logic and `HandDetector` class.
* `requirements.txt`: Project dependencies.
* `hand_landmarker.task`: MediaPipe pre-trained model.