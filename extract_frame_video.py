import cv2

# Đường dẫn video
video_path = './image_hunonic_device/7178825187594.mp4'

# Thời điểm muốn cắt frame (tính bằng giây)
time_in_seconds = 8  # ví dụ 10 giây

# Mở video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Không thể mở video")
    exit()

# Lấy FPS của video
fps = cap.get(cv2.CAP_PROP_FPS)

# Tính frame số tương ứng với thời điểm
frame_number = int(time_in_seconds * fps)

# Đặt vị trí của video tới frame đó
cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

# Đọc frame
ret, frame = cap.read()

if ret:
    # Hiển thị frame
    cv2.imshow('Frame tại {} giây'.format(time_in_seconds), frame)
    cv2.waitKey(0)  # nhấn phím bất kỳ để đóng cửa sổ
    cv2.destroyAllWindows()

    # Nếu muốn lưu frame ra file
    cv2.imwrite('frame_at_{}s.jpg'.format(time_in_seconds), frame)
else:
    print("Không thể đọc frame tại thời điểm {} giây".format(time_in_seconds))

cap.release()
