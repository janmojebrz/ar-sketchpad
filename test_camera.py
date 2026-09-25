import cv2
import time
import numpy as np

print("Step 1: Trying to open camera...")
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    print("Step 2: Camera did NOT open.")
else:
    print("Step 2: Camera opened successfully!")
    time.sleep(2)

    success = False
    frame = None
    for attempt in range(15):
        success, frame = cap.read()
        if success:
            break
        time.sleep(0.3)

    print(f"Step 3: Frame read success = {success}")

    if success:
        print(f"Step 3b: Frame shape = {frame.shape}")
        print(f"Step 3c: Average brightness = {np.mean(frame):.2f} (0 = fully black, 255 = fully white)")
        cv2.imshow("Test Window", frame)
        print("Step 4: Showing window. Press any key in it to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

cap.release()
print("Done.")