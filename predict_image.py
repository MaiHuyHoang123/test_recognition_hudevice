# prompt: dự đoán với ảnh đầu vào như trên sau đó lưu lại vào thư mục output_PPE
import os
import cv2
import random
from ultralytics import YOLO

# Load mô hình đã huấn luyện
model = YOLO('./train_2_v1/train/weights/best.pt')  # 'best.pt' là đường dẫn đến mô hình đã được train
# model = YOLO('./train_v6/train2/weights/best.pt')  # 'best.pt' là đường dẫn đến mô hình đã được train

# Đọc hình ảnh đầu vào
img = cv2.imread('./image_test/540730208_4071840056388048_4103331862496398246_n.jpg')  # Đọc hình ảnh
# Thực hiện dự đoán trên hình ảnh
results = model(img, imgsz=960, conf=0.6)

# Lưu kết quả dự đoán vào thư mục output_PPE
os.makedirs('./inference', exist_ok=True)

if results:
        annotated_frame = results[0].plot()
        for box in results[0].boxes:
            class_id = int(box.cls.item())  # Chuyển đổi class_id thành số nguyên
            confidence = box.conf.item()
            xyxy = box.xyxy[0].tolist()
            x1, y1, x2, y2 = map(int, xyxy)
            label = model.names[class_id]
            color = (0, 255, 0)  # Green

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 10)

            # Text settings
            text_color = (0, 0, 0)  # Black text

            # Calculate text size and position for centering
            (text_width, text_height), _ = cv2.getTextSize(f"{label} {confidence:.2f}", cv2.FONT_HERSHEY_SIMPLEX, 2, 5)
            text_x = x1
            text_y = y1 - 10 if y1 - 10 > 10 else y1 + text_height + 10

            # Draw filled rectangle behind the text for better visibility
            cv2.rectangle(img, (text_x - 20, text_y - text_height - 20), (text_x + text_width, text_y + 5), color, -1)
            cv2.putText(img, f"{label} {confidence:.2f}", (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 2, text_color, 2)
random_number = random.randint(0, 100000)
output_path = os.path.join('./inference/', f'predicted_image_{random_number}.jpg')  # Đường dẫn để lưu hình ảnh
cv2.imwrite(output_path, img)
print(f"Hình ảnh đã được lưu tại: {output_path}")

