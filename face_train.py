import cv2
import numpy as np
from os import listdir
from os.path import isfile, join
import os

data_path = './dataset/'
faces = []
labels = []
label_map = {}
current_id = 0

for person in listdir(data_path):
    person_path = join(data_path, person)
    if not os.path.isdir(person_path): continue
    label_map[current_id] = person
    for f in listdir(person_path):
        if f.endswith('.jpg'):
            img_path = join(person_path, f)
            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            faces.append(image)
            labels.append(current_id)
    current_id += 1

face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_recognizer.train(faces, np.array(labels))
face_recognizer.write('trainer.yml')

# Save label_map
import pickle
with open("labels.pickle", "wb") as f:
    pickle.dump(label_map, f)

print("Training complete!")
