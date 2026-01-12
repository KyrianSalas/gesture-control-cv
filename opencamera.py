import cv2
import math
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

from pycaw.pycaw import AudioUtilities
MODEL_PATH = "hand_landmarker.task"

device = AudioUtilities.GetSpeakers()


# Create a hand landmarker instance with the live stream mode:
# def print_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
#     print('hand landmarker result: {}'.format(result))


# with HandLandmarker.create_from_options(options) as landmarker:
#   # The landmarker is initialized. Use it here.
#   # ...
#   ...
    
class HandDetector:
    def __init__(self, volume_controller):

        base_options = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            running_mode=mp.tasks.vision.RunningMode.IMAGE 
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.volume_controller = volume_controller
        self.volume_level = volume_controller.GetMasterVolumeLevel()
        
        
    def find_hands(self, img):
        h, w, c = img.shape
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        result = self.detector.detect(mp_image)
        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                thumb_tip = hand_landmarks[4]
                index_tip = hand_landmarks[8]
                
                thumb_x, thumb_y = int(thumb_tip.x * w), int(thumb_tip.y * h)
                index_x, index_y = int(index_tip.x * w), int(index_tip.y * h)
            
                cv2.circle(img, (thumb_x, thumb_y), 10, (255, 0, 255), cv2.FILLED)
                cv2.circle(img, (index_x, index_y), 10, (255, 0, 255), cv2.FILLED)
                distance = self.calc_distance(thumb_x, thumb_y, index_x, index_y)
                self.volume_level = np.interp(distance, [20, 180], [0.0, 1.0])
                self.set_volume()
                cx, cy = (thumb_x + index_x) // 2, (thumb_y + index_y) // 2
                cv2.circle(img, (cx, cy), 10, (0, 0, 255), cv2.FILLED)
                cv2.line(img, (thumb_x, thumb_y), (index_x, index_y), (0, 255, 0), 2)
                
        return img

    def calc_distance(self, thumb_x, thumb_y, index_x, index_y):
        distance = math.hypot(index_x - thumb_x, index_y - thumb_y)
        return distance
    
    def set_volume(self):
        print(self.volume_level)
        final_vol = max(0.0, min(1.0, float(self.volume_level)))

        self.volume_controller.SetMasterVolumeLevelScalar(final_vol, None)
def main():
    window_name = "Gesture Volume Control"
    cap = cv2.VideoCapture(0)
    cv2.namedWindow(window_name)
    volume_controller = device.EndpointVolume
    detector = HandDetector(volume_controller)
    
    
    print(f"Audio output: {device.FriendlyName}")
    print(f"- Muted: {bool(volume_controller.GetMute())}")
    print(f"- Volume level: {volume_controller.GetMasterVolumeLevel()} dB")
    print(f"- Volume range: {volume_controller.GetVolumeRange()[0]} dB - {volume_controller.GetVolumeRange()[1]} dB")
    
    
    while True:
        success, img = cap.read()
        if not success:
            break
            
        img = detector.find_hands(img)
        cv2.imshow(window_name, img)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()