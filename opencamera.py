import cv2
import math
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
from pycaw.pycaw import AudioUtilities
MODEL_PATH = "hand_landmarker.task"

device = AudioUtilities.GetSpeakers()

    
class HandDetector:
    def __init__(self, volume_controller):

        base_options = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            running_mode=mp.tasks.vision.RunningMode.IMAGE 
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.volume_controller = volume_controller
        self.volume_level = volume_controller.GetMasterVolumeLevelScalar()
        self.is_grabbing = False
        self.start_y = 0
        self.start_vol = 0
        self.sensitivity = 150
        
        
        
    def find_hands(self, img):
        h, w, c = img.shape
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        result = self.detector.detect(mp_image)
        
        cv2.rectangle(img, (50, 400), (300, 435), (100, 100, 100), 3)
        vol_bar = np.interp(self.volume_level, [0, 1], [50, 300])
        cv2.rectangle(img, (50, 400), (int(vol_bar), 435), (0, 255, 0), cv2.FILLED)
        cv2.putText(img, f'{int(self.volume_level * 100)}%', (310, 430), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
        
        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                thumb_tip = hand_landmarks[4]
                index_tip = hand_landmarks[8]
                hand_loc = hand_landmarks[9] # knuckle
                
                thumb_x, thumb_y = int(thumb_tip.x * w), int(thumb_tip.y * h)
                index_x, index_y = int(index_tip.x * w), int(index_tip.y * h)
                cx, cy = (thumb_x + index_x) // 2, (thumb_y + index_y) // 2
                distance = self.calc_distance(thumb_x, thumb_y, index_x, index_y)
                
                hand_x, hand_y = int(hand_loc.x * w), int(hand_loc.y * h)
                cv2.circle(img, (hand_x, hand_y), 10, (255, 0, 255), cv2.FILLED)
                if distance < 80:
                    if not self.is_grabbing:
                        self.start_y = hand_y
                        self.start_vol = self.volume_level
                        self.is_grabbing = True
                                            
                    travel = (self.start_y - hand_y) / self.sensitivity
                    cv2.circle(img, (thumb_x, thumb_y), 10, (255, 0, 255), cv2.FILLED)
                    cv2.circle(img, (index_x, index_y), 10, (255, 0, 255), cv2.FILLED)

            
                    target_vol = self.start_vol + travel
                    self.set_volume_level((target_vol - self.volume_level) * 0.1)
                    self.set_volume()
                    
                    
                    cv2.circle(img, (cx, cy), 10, (0, 0, 255), cv2.FILLED)
                    cv2.line(img, (thumb_x, thumb_y), (index_x, index_y), (0, 255, 0), 2)
                else:
                    self.is_grabbing = False
                    cv2.circle(img, (cx, cy), 15, (0, 0, 255), 2)
        else:
            self.is_grabbing = False          
        return img
    def set_volume_level(self, change):
        self.volume_level = max(0.0, min(1.0, float(self.volume_level + change)))
    def calc_distance(self, first_x, first_y, second_x, second_y):
        distance = math.hypot(second_x - first_x, second_y - first_y)
        return distance
    
    def set_volume(self):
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
    
    pTime = 0
    while True:
        success, img = cap.read()
        if not success:
            break
            
        img = detector.find_hands(img)
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime
        cv2.putText(img, f'FPS: {int(fps)}', (40, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 0, 0), 2)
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