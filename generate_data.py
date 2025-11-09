import cv2
import time

camera = cv2.VideoCapture(0)
cv2.namedWindow('Collecting data', cv2.WINDOW_NORMAL)

interval = 5
count = 0

while True:
    ret, frame = camera.read()
    count += 1
    if count % interval == 0:
        cv2.imwrite(f'./face_data/thanh/{count}.jpg', frame)

    cv2.imshow(f'Collecting data', frame)
    if cv2.waitKey(10) == ord('q'):
        break
camera.release()
cv2.destroyAllWindows()
