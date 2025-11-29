import streamlit as st
import cv2
import numpy as np
from keras.models import load_model

# Load Haarcascade for face detection
hfile = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(hfile)

if face_cascade.empty():
    st.error("Failed to load face cascade classifier. Check the path.")
else:
    st.success("Face cascade loaded successfully.")

# Load the trained emotion recognition model
model = load_model("emotion_expression.keras", compile=False)

# Emotion labels
labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'}

# Function to preprocess face image
def extractfeatures(image):
    feature = np.array(image)
    feature = feature.reshape(1, 48, 48, 1)
    return feature / 255.0

st.title("😃 Emotion Recognition from Camera Snapshot")

st.write("Take a photo and I’ll try to detect your emotion from your face.")

# Use browser camera (works in Streamlit Cloud)
img_file = st.camera_input("📷 Take a picture")

if img_file is not None:
    # Convert uploaded image to OpenCV format
    file_bytes = np.asarray(bytearray(img_file.getvalue()), dtype=np.uint8)
    frame = cv2.imdecode(file_bytes, 1)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    if len(faces) == 0:
        st.warning("No face detected. Try again with a clear frontal face.")
    else:
        for (x, y, w, h) in faces:
            face_img = gray[y:y + h, x:x + w]
            face_img = cv2.resize(face_img, (48, 48))
            img = extractfeatures(face_img)
            pred = model.predict(img)
            label = labels[pred.argmax()]

            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")
        st.success(f"Detected emotion: **{label}**")



