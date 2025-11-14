import os
import cv2
import random
from ultralytics import YOLO

# Load mô hình đã huấn luyện
model = YOLO('./train_2_v1/train/weights/best.pt')  # 'best.pt' là đường dẫn đến mô hình đã được train

# Đường dẫn đến video đầu vào
video_path = './image_hunonic_device/7181287550685.mp4'  # Thay thế bằng đường dẫn thực tế của video

# Mở video đầu vào
cap = cv2.VideoCapture(video_path)

# Kiểm tra xem video có mở được không
if not cap.isOpened():
    print("Không thể mở video")
    exit()
frame_count = 0

while True:
    # Đọc từng khung hình từ video
    ret, frame = cap.read()
    # Kiểm tra xem còn khung hình nào không
    if not ret:
        break
    results = model(frame, imgsz=960, conf=0.6)

    # Hiển thị kết quả dự đoán trên khung hình
    if results:
        annotated_frame = results[0].plot()
        for box in results[0].boxes:
            class_id = int(box.cls.item())  # Chuyển đổi class_id thành số nguyên
            confidence = box.conf.item()
            xyxy = box.xyxy[0].tolist()
            x1, y1, x2, y2 = map(int, xyxy)
            label = model.names[class_id]
            color = (0, 255, 0)  # Green
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 10)

            # Text settings
            text_color = (0, 0, 0)  # Black text

            # Calculate text size and position for centering
            (text_width, text_height), _ = cv2.getTextSize(f"{label} {confidence:.2f}", cv2.FONT_HERSHEY_SIMPLEX, 1, 5)
            text_x = x1
            text_y = y1 - 10 if y1 - 10 > 10 else y1 + text_height + 10

            # Draw filled rectangle behind the text for better visibility
            cv2.rectangle(frame, (text_x -20, text_y - text_height - 20), (text_x + text_width, text_y + 5), color, -1)
            cv2.putText(frame, f"{label} {confidence:.2f}", (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 3)


    # Ghi khung hình đã được chú thích vào video đầu ra
    # Hiển thị video trực tiếp
    cv2.imshow('YOLO Inference', frame)
    frame_count += 1

    # Thoát nếu nhấn phím 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

print(f"{frame_count} frame đã được hiển thị")
cap.release()
cv2.destroyAllWindows()
