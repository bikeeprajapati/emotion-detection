import cv2

def capture_frame():
    cap =cv2.VideoCapture(0)
    
    if not cap.isopened():
        print("Failed to open webcam")
        return None
    
    
    ret ,frame = cap.read()
    cap.release()
    
    
    return frame if ret else None