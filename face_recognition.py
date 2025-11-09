import cv2
import pickle
from function import my_detect
import time

# Load model và encoder
model = pickle.load(open('models/face_recognizer.pickle', 'rb'))
le = pickle.load(open('models/label_encoder.pickle', 'rb'))
print(len(le.classes_))
print(le.classes_)
# load model: face detection & descriptor
detector_model = cv2.dnn.readNetFromCaffe('./models/deploy.prototxt.txt',
                                          './models/res10_300x300_ssd_iter_140000_fp16.caffemodel')
descriptor_model = cv2.dnn.readNetFromTorch('./models/openface.nn4.small2.v1.t7')

# Mở webcam
cap = cv2.VideoCapture(0)

while True:

    start_time = time.time()
    ret, frame = cap.read()
    if not ret:
        break
    end_time = time.time()
    # calculate FPS
    fps = 1 / (end_time - start_time)
    # saving temporary for detection
    cv2.imwrite('temp.jpg', frame)
    vector = my_detect('temp.jpg', detector_model, descriptor_model)
    # print(vector)
    if vector is not None:

        vector_flat = vector.flatten().reshape(1, -1)
        pred = model.predict(vector_flat)
        label = le.inverse_transform(pred)[0]  # person info
        label_str = str(label).upper()
        # cv2.putText(frame, label_str, (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        # init cascase classifier for face recognition
        face_cascase = cv2.CascadeClassifier('./data/haarcascade_frontalface_default.xml')
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascase.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, label_str + f' - FPS: {fps:.2f}', (x - 20, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 0, 255), 2)
    cv2.imshow('Face Recognition', frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
