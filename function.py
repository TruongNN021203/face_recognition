import cv2
import numpy as np


def my_detect(img_path, detector_model, descriptor_model):
    img = cv2.imread(img_path)
    # copy to other
    img_copy = img.copy()

    # get height and width os image
    height, width = img.shape[:2]

    # standardize input data
    img_blob = cv2.dnn.blobFromImage(img_copy, 1.0, (300, 300), (104, 177, 123), crop=False, swapRB=False)
    detector_model.setInput(img_blob)
    # face recognize
    detections = detector_model.forward()
    # print(detections.shape)
    # choose the highest reliable face
    i = np.argmax(detections[0, 0, :, 2])  # first item, first face, all value, and from index 2
    confidence = detections[0, 0, i, 2]  # find the confident value of face i that just found
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.2:
            box = detections[0, 0, i, 3:7] * np.array([width, height, width, height])
            (startX, startY, endX, endY) = box.astype("int")
            # detecting face area
            roi_img = img[startY:endY, startX:endX]
            face_blob = cv2.dnn.blobFromImage(roi_img, 1.0, (96, 96), (104, 177, 123))
            descriptor_model.setInput(face_blob)

            # performing detect feature
            vectors = descriptor_model.forward()

            return vectors
