import cv2

cap = cv2.VideoCapture("C:/Users/itsme/Downloads/4-way.mp4.mp4")
ret, frame = cap.read()
if ret:
    print("Video Dimensions:", frame.shape[1], "x", frame.shape[0])
cap.release()
