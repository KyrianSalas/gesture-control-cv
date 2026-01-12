import cv2
import time
from pycaw.pycaw import AudioUtilities
from hand_detector import HandDetector

def main():
    devices = AudioUtilities.GetSpeakers()
    interface = devices.EndpointVolume
    detector = HandDetector(
        volume_controller=interface,
        sensitivity=150,      # Smaller is more sensitive
        pinch_threshold=60 
    )
    cap = cv2.VideoCapture(0)
    pTime = 0

    while True:
        
        success, img = cap.read()
        if not success: break
        
        img = detector.find_hands(img)
        
        # Calc fps
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime
        cv2.putText(img, f'FPS: {int(fps)}', (20, 50), 
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)
        
        cv2.imshow("Volume Control", img)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
        if cv2.getWindowProperty("Volume Control", cv2.WND_PROP_VISIBLE) < 1: break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()