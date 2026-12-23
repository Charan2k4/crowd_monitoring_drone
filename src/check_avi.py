
import cv2

path = r"videos\PICT0009.AVI"
cap = cv2.VideoCapture(path)

print("Opened:", cap.isOpened())
print("Reported frame count:", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

decoded = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    decoded += 1

cap.release()
print("Actually decoded frames:", decoded)
