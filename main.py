# realtime_yolo_camera.py
# Yêu cầu: Python 3.8+, opencv-python, torch (v1.8+)
# Giả định: model trả về boxes dạng [x1,y1,x2,y2,conf,class]

import time
from typing import List
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ----- Cấu hình -----
WEIGHTS = "./train_v6/trainv2/weights/best.pt"   # <-- đổi đường dẫn tới model của bạn
DEVICE = "cpu"
CONF_THRESH = 0.5       # ngưỡng confidence để vẽ
INPUT_SIZE = 1280         # kích thước resize đầu vào (vuông) - tùy model
CAMERA_ID = 1            # id camera (0 mặc định)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Các nhãn bạn gửi
CLASS_NAMES: List[str] = ['aptomat notec', 'ble premium', 'bo dieu khien trung tam hunonic homeserver', 'bo trung tam RF', 'cam bien cau thang', 'cam bien chuyen dong', 'cam bien cua', 'cam bien hien dien', 'cam bien khoi', 'cam bien nhiet do-do am', 'camera icat indoor', 'camera icat mini', 'camera icat outdoor', 'chuong cua hunonic noka', 'cong tac ble luxury', 'cong tac cam ung', 'cong tac chong giat', 'cong tac cua cuon', 'cong tac datic basic', 'cong tac sim noma', 'cong tac wifi mini', 'dui den wifi', 'entec', 'hunonic gate', 'ir smart', 'khoa tadolock', 'lahu', 'lahu rtc', 'module input', 'o cam may bom sps', 'sk01', 'sk18', 'thiet bi an toan dien batec', 'thiet bi chong trom CT01', 'thiet bi rem']

# ----- Hàm tiện ích -----
def letterbox(im, new_shape=(INPUT_SIZE, INPUT_SIZE), color=(114,114,114)):
    """ Resize và pad giữ tỉ lệ (giống nhiều repo YOLO) """
    shape = im.shape[:2]  # h, w
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    # resize
    im_resized = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    # pad
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im_padded = cv2.copyMakeBorder(im_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im_padded, r, (left, top)

def xyxy_to_int(box):
    return [int(x) for x in box]

# ----- Load model (dùng torch.hub custom) -----
# Mình cố gắng dùng cách chung: torch.hub.load('ultralytics/yolov5', 'custom', path=WEIGHTS)
# Nếu bạn dùng ultralytics v8+ có thể đổi sang: from ultralytics import YOLO; model = YOLO(WEIGHTS)
print(f"Loading model {WEIGHTS} on {DEVICE} ...")
model = YOLO(WEIGHTS)
model.eval()

# ----- Capture và loop -----
cap = cv2.VideoCapture(CAMERA_ID)
if not cap.isOpened():
    raise RuntimeError(f"Không mở được camera id={CAMERA_ID}")

prev_time = time.time()
frame_count = 0
fps = 0.0

print("Bắt đầu đọc camera. Nhấn 'q' để thoát.")
while True:
    ret, frame = cap.read()
    if not ret:
        print("Không đọc được frame từ camera.")
        break

    orig_h, orig_w = frame.shape[:2]

    # preprocess: letterbox + BGR->RGB + normalize
    img, ratio, (pad_x, pad_y) = letterbox(frame, new_shape=(INPUT_SIZE, INPUT_SIZE))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_norm = img_rgb.astype(np.float32) / 255.0
    # HWC -> CHW
    img_tensor = torch.from_numpy(img_norm).permute(2,0,1).unsqueeze(0).to(DEVICE)

    # inference
    with torch.no_grad():
      res = model.predict(img_tensor, imgsz=INPUT_SIZE, device=DEVICE)
      # try to extract boxes - this depends on ultralytics version
      # We attempt to get res[0].boxes.xyxy, res[0].boxes.conf, res[0].boxes.cls
      boxes = getattr(res[0].boxes, 'xyxy', None)
      confs = getattr(res[0].boxes, 'conf', None)
      cls = getattr(res[0].boxes, 'cls', None)
      if boxes is None:
          det = np.empty((0,6))
      else:
          det = np.concatenate([boxes.cpu().numpy(), confs.cpu().numpy().reshape(-1,1), cls.cpu().numpy().reshape(-1,1)], axis=1)

    # det: Nx6 (x1,y1,x2,y2,conf,class) in resized+padded image space
    # filter by conf
    draw = frame.copy()
    if det is not None and len(det):
        for *xyxy, conf, cls in det:
            if conf < CONF_THRESH:
                continue
            x1, y1, x2, y2 = xyxy
            # remove padding & scale back to original frame coords
            x1 = (x1 - pad_x) / ratio
            y1 = (y1 - pad_y) / ratio
            x2 = (x2 - pad_x) / ratio
            y2 = (y2 - pad_y) / ratio
            x1i, y1i, x2i, y2i = xyxy_to_int([x1,y1,x2,y2])
            class_id = int(cls)
            label = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"id:{class_id}"
            # draw box
            cv2.rectangle(draw, (x1i,y1i), (x2i,y2i), (0,255,0), 2)
            # label background
            txt = f"{label} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, FONT, 0.5, 1)
            cv2.rectangle(draw, (x1i, y1i - th - 6), (x1i + tw + 4, y1i), (0,255,0), -1)
            cv2.putText(draw, txt, (x1i + 2, y1i - 4), FONT, 0.5, (0,0,0), 1, cv2.LINE_AA)

    # FPS calc
    frame_count += 1
    if frame_count >= 5:
        now = time.time()
        fps = frame_count / (now - prev_time)
        prev_time = now
        frame_count = 0
    cv2.putText(draw, f"FPS: {fps:.1f}", (10, 20), FONT, 0.6, (0,255,255), 2)

    # show
    cv2.imshow("YOLO Realtime", draw)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
