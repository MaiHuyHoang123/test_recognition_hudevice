import cv2

def list_available_cameras(max_tested=10):
    available_cams = []
    for i in range(max_tested):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            available_cams.append(i)
            cap.release()
    return available_cams

cameras = list_available_cameras()
print("Camera khả dụng:", cameras)