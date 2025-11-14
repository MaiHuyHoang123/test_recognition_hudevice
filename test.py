# prompt: dự đoán với ảnh đầu vào như trên sau đó lưu lại vào thư mục output_PPE
import os
import cv2
import random
from ultralytics import YOLO

# Load mô hình đã huấn luyện
model = YOLO('./train_2_v1/train/weights/best.pt')  # 'best.pt' là đường dẫn đến mô hình đã được train
# model = YOLO("yolo11n.pt")

# Đọc hình ảnh đầu vào
img = cv2.imread('./image_test/540730208_4071840056388048_4103331862496398246_n.jpg')  # Đọc hình ảnh
# Thực hiện dự đoán trên hình ảnh
results = model(img, imgsz=960, conf=0.6, save=True, visualize=True)

print(results[0].boxes)
