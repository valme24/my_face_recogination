import cv2
import numpy as np
import pickle
import serial
import serial.tools.list_ports

# Load Haar cascade for face detection
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Load the trained face recognizer
face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_recognizer.read("trainer.yml")

# Load label mappings
with open("labels.pickle", "rb") as f:
    label_map = pickle.load(f)
    label_map = {v: k for k, v in label_map.items()}  # Reverse mapping: ID → Name

# Start video capture
cap = cv2.VideoCapture(0)

# Setup serial communication (only once)
ports = list(serial.tools.list_ports.comports())
if not ports:
    print("No serial ports found.")
    ser = None
else:
    port = ports[0].device
    print(f"Connecting to {port}")
    try:
        ser = serial.Serial(port, 9600)
        print("Serial port connected.")
    except serial.SerialException as e:
        print(f"Failed to open serial port: {e}")
        ser = None

print("[INFO] Starting face recognition. Press 'Enter' to exit...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to capture frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y + h, x:x + w]
        roi_gray = cv2.resize(roi_gray, (200, 200))

        try:
            label_id, confidence = face_recognizer.predict(roi_gray)

            if confidence < 50: # Confidence threshold
                name = label_map.get(label_id, "ansh")
                label_text = f"{name} ({round(confidence, 2)})"
                
                # Send signal only if serial is connected
                if ser:
                    ser.write(b'a')
                    print("Data sent to the serial port.")
            else:
                label_text = "unknown"

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, label_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        except Exception as e:
            print(f"Prediction error: {e}")
            cv2.putText(frame, "Error", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Face Recognition", frame)

    # Press 'Enter' key to exit (ASCII 13)
    if cv2.waitKey(1) == 13:
        break

# Clean up
cap.release()
cv2.destroyAllWindows()
if ser:
    ser.close()
    print("Serial port closed.")

