import cv2
import math
import mediapipe as mp
import numpy as np

class HandDetector:
    def __init__(self, volume_controller, model_path="hand_landmarker.task", sensitivity=300, pinch_threshold=60):
        # Configuration Variables
        self.sensitivity = sensitivity
        self.pinch_threshold = pinch_threshold
        
        # MediaPipe Setup
        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            running_mode=mp.tasks.vision.RunningMode.IMAGE 
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        
        # Volume State
        self.volume_controller = volume_controller
        self.volume_level = volume_controller.GetMasterVolumeLevelScalar()
        self.is_grabbing = False
        self.start_y = 0
        self.start_vol = 0

    def find_hands(self, img):
        h, w, c = img.shape
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        result = self.detector.detect(mp_image)
        
        # Horizontal Hud BAR
        self._draw_hud(img)
        
        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                thumb = hand_landmarks[4]
                index = hand_landmarks[8]
                knuckle = hand_landmarks[9]
                
                # Pixel Conversion
                tx, ty = int(thumb.x * w), int(thumb.y * h)
                ix, iy = int(index.x * w), int(index.y * h)
                kx, ky = int(knuckle.x * w), int(knuckle.y * h)
                cx, cy = (tx + ix) // 2, (ty + iy) // 2
                
                distance = math.hypot(ix - tx, iy - ty)
                
                # Pinch Detection
                if distance < self.pinch_threshold:
                    if not self.is_grabbing:
                        self.start_y = ky
                        self.start_vol = self.volume_level
                        self.is_grabbing = True
                    
                    travel = (self.start_y - ky) / self.sensitivity
                    target_vol = self.start_vol + travel
                    
                    # To ensure smoother updates and not snapping around
                    self.volume_level += (target_vol - self.volume_level) * 0.1
                    self.volume_level = np.clip(self.volume_level, 0.0, 1.0)
                    self._apply_volume()
                    
                    cv2.line(img, (tx, ty), (ix, iy), (0, 255, 0), 3)
                else:
                    self.is_grabbing = False
                    cv2.circle(img, (cx, cy), 10, (0, 0, 255), 2)
                    
        return img

    def _draw_hud(self, img):
        # Horizontal Bar
        cv2.rectangle(img, (50, 400), (300, 430), (100, 100, 100), 2)
        vol_width = int(np.interp(self.volume_level, [0, 1], [50, 300]))
        cv2.rectangle(img, (50, 400), (vol_width, 430), (0, 255, 0), cv2.FILLED)
        cv2.putText(img, f'{int(self.volume_level*100)}%', (310, 425), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    def _apply_volume(self):
        self.volume_controller.SetMasterVolumeLevelScalar(float(self.volume_level), None)