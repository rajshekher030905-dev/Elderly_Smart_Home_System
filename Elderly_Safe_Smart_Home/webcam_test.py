import cv2
import time

print("Starting USB webcam test...")

camera_index = None

for i in range(5):
    camera = cv2.VideoCapture(i, cv2.CAP_DSHOW)

    if camera.isOpened():
        ret, frame = camera.read()

        if ret:
            camera_index = i
            print(f"SUCCESS: Webcam found at index {i}")
            break

    camera.release()

if camera_index is None:
    print("ERROR: No webcam found.")
    raise SystemExit

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = camera.read()

    if not ret:
        break

    cv2.imshow("Live Webcam Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()