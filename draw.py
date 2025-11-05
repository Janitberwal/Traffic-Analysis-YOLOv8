import cv2
import numpy as np

# --- Step 1: Extract first frame from video ---
video_path = "C:/Users/itsme/Downloads/4-way.mp4.mp4"  # <-- your video
cap = cv2.VideoCapture(video_path)

ret, frame = cap.read()
if not ret:
    print("❌ Could not read video. Check path or file.")
    exit()

cv2.imwrite("frame.jpg", frame)
cap.release()
print("✅ Saved frame as frame.jpg")

# --- Step 2: Open frame and record clicked coordinates ---
frame = cv2.imread("frame.jpg")
points = []

def click_event(event, x, y, flags, params):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"({x}, {y})")
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow("Frame", frame)

print("\n👉 Click 4 points around one entry or exit zone (clockwise or counterclockwise).")
print("When done, press any key to close the window.\n")

cv2.imshow("Frame", frame)
cv2.setMouseCallback("Frame", click_event)
cv2.waitKey(0)
cv2.destroyAllWindows()

print("\nClicked Points:", points)
