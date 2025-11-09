import numpy as np
import pandas as pd
import os
import pickle
import cv2
import function
from function import my_detect

# face detection model
faceDetectionModel = './models/res10_300x300_ssd_iter_140000_fp16.caffemodel'
# os.listdir(faceDetectionModel)

# architectural description
face_detection_proto = './models/deploy.prototxt.txt'

# face descriptor
face_descriptor = './models/openface.nn4.small2.v1.t7'

# using Opencv dnn to read face's description
detector_model = cv2.dnn.readNetFromCaffe(face_detection_proto, faceDetectionModel)
# đọc mô hình đặt tả khuôn mặc từ file torch
descriptor_model = cv2.dnn.readNetFromTorch(face_descriptor)
data = dict(data=[], label=[])
folder_path = './face_data'
img_path = ''
for person_name in os.listdir(folder_path):
    person_folder = os.path.join(folder_path, person_name)
    if not os.path.isdir(person_folder):
        continue
    for filename in os.listdir(person_folder):
        try:
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(person_folder, filename)

                # def my_detect(img_path, detector_model, descriptor_model):
                vector = my_detect(img_path, detector_model, descriptor_model)
                if vector is not None:
                    # data['label'].append(person_name)
                    # data['data'].append(vector)
                    data['label'].append(person_name)
                    data['data'].append(vector.flatten())

                    print('Detect feature successful')
        except:
            pass
data.keys()
# create a series from dictionary
labelSeries = pd.Series(data['label'])
# counting number of present of each label(number feature per person)
labelCounts = labelSeries.value_counts()

# # saving data in to file
# pickle.dump(data['data'], open('E:/school_feature.pickle', 'wb'))
pickle.dump(data, open('models/school_feature.pickle', 'wb'))
