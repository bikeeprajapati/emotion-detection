from fastapi import FastAPI, WebSocket
import cv2
import numpy as np
from .models import emotion_model

app = FastAPI()

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

@app.websocket("/ws")
async def emotion_stream(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            # Receive bytes safely
            try:
                data = await ws.receive_bytes()
            except Exception:
                await ws.send_text("ErrorReceivingFrame")
                continue

            # Decode JPEG bytes to image
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is None:
                await ws.send_text("InvalidFrame")
                continue

            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Detect faces
            faces = face_detector.detectMultiScale(gray, 1.3, 5)

            if len(faces) > 0:
                x, y, w, h = faces[0]
                face_img = gray[y:y+h, x:x+w]
                try:
                    emotion = emotion_model.predict(face_img)
                except Exception:
                    emotion = "PredictionError"
            else:
                emotion = "NoFace"

            # Send emotion back to client
            await ws.send_text(emotion)

    except Exception as e:
        print("WebSocket closed due to error:", e)

    finally:
        await ws.close()
