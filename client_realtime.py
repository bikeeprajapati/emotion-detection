import streamlit as st
import cv2
from src.models import emotion_model
import numpy as np

st.title("Real-Time Emotion Detection")
FRAME_WINDOW = st.image([])

# Use DirectShow backend for Windows
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

stframe = st.empty()

while True:
    ret, frame = cap.read()
    if not ret:
        st.warning("Unable to access camera")
        break

    # Resize frame to reduce memory usage
    frame = cv2.resize(frame, (640, 480))

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_img = gray[y:y+h, x:x+w]
        try:
            emotion = emotion_model.predict(face_img)
        except Exception as e:
            emotion = "Error"
            st.error(f"Prediction error: {e}")

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
