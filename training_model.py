import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

# loading detected data
data_list = pickle.load(open('models/school_feature.pickle', 'rb'))
print(set(data_list['label']))
# building x and y
# flatten to suite with 1D array
X = np.array([v.flatten() for v in data_list['data']])
y = np.array(data_list['label'])
print("X shape:", X.shape)
# encoding label
le = LabelEncoder()
y_enc = le.fit_transform(y)

# train SVM
model = SVC(kernel='linear', probability=True)
model.fit(X, y_enc)

# save model and encoder
pickle.dump(model, open('models/face_recognizer.pickle', 'wb'))
pickle.dump(le, open('models/label_encoder.pickle', 'wb'))

print("Training finished")
