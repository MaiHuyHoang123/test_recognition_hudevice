import torch
from ultralytics import YOLO
import numpy as np

# -----------------------------------------------------
# Cấu hình
# -----------------------------------------------------

# Giả định hai mô hình YOLOv11 (ví dụ: v11n và v11s)
# Thay thế bằng đường dẫn/tên file mô hình thực tế của bạn
MODEL_A_PATH = './train_v6/train2/weights/best.pt'  # Mô hình A
MODEL_B_PATH = './train_v6/train/weights/best.pt'  # Mô hình B

# Hình ảnh đầu vào (giả định shape (1, 3, 640, 640))
# Sử dụng tensor ngẫu nhiên để mô phỏng hình ảnh đầu vào
IMG_SIZE = 640
dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE) 

# Dictionary để lưu trữ các tensor trích xuất
intermediate_tensors = {
    'model_A': {},
    'model_B': {}
}

# -----------------------------------------------------
# 1. Định nghĩa Hàm Hook để Trích Xuất Tensor
# -----------------------------------------------------

def create_hook(model_name, layer_name):
    """Tạo hàm hook để lưu trữ tensor đầu ra của một lớp."""
    def hook_fn(module, input, output):
        # Lưu tensor đầu ra (output)
        # Sẽ lưu tensor CPU để tránh lỗi khi so sánh tensor trên các thiết bị khác nhau (GPU/CPU)
        intermediate_tensors[model_name][layer_name] = output.detach().cpu()
    return hook_fn

# -----------------------------------------------------
# 2. Tải Mô Hình và Đăng Ký Hook
# -----------------------------------------------------

# Tải mô hình A và B
model_A = YOLO(MODEL_A_PATH)
model_B = YOLO(MODEL_B_PATH)

# Lấy các module cần so sánh (ví dụ: các khối C3K2 hoặc C2PSA trong Neck hoặc Backbone)
# Cấu trúc của mô hình YOLO (từ Ultralytics) thường là: 
# model.model.model (list of modules) -> [0], [1], ..., [N]
# Bạn cần kiểm tra cấu trúc mô hình của mình. Ví dụ, chúng ta sẽ chọn một vài lớp Convolution và một khối C3K2.

# Ví dụ các chỉ mục lớp cần trích xuất (có thể khác nhau tùy vào phiên bản YOLOv11)
# Thử chọn 3 điểm: đầu Backbone, giữa Backbone, cuối Neck (trước Head)
layer_indices = {
    'conv_0': 0, 
    'C3K2_block': 4, 
    'neck_concat': 12,
    'c3k2_22': 22
}

# Đăng ký hook cho Mô hình A
for name, idx in layer_indices.items():
    layer = model_A.model.model[idx]
    # Đăng ký hook cho layer
    layer.register_forward_hook(create_hook('model_A', name))

# Đăng ký hook cho Mô hình B
for name, idx in layer_indices.items():
    layer = model_B.model.model[idx]
    layer.register_forward_hook(create_hook('model_B', name))

# -----------------------------------------------------
# 3. Thực hiện Suy Luận (Forward Pass)
# -----------------------------------------------------

# Đảm bảo mô hình ở chế độ đánh giá
model_A.model.eval()
model_B.model.eval()

with torch.no_grad():
    # Chạy inference
    model_A(dummy_input) 
    model_B(dummy_input)

# -----------------------------------------------------
# 4. So Sánh và Phân Tích Tensor
# -----------------------------------------------------

print("--- BẮT ĐẦU SO SÁNH TENSOR TRUNG GIAN ---")

for layer_name in layer_indices.keys():
    tensor_A = intermediate_tensors['model_A'].get(layer_name)
    tensor_B = intermediate_tensors['model_B'].get(layer_name)

    if tensor_A is None or tensor_B is None:
        print(f"LỖI: Không trích xuất được tensor cho lớp: {layer_name}. Vui lòng kiểm tra lại chỉ mục layer.")
        continue

    # Kiểm tra Shape
    shape_A = tensor_A.shape
    shape_B = tensor_B.shape
    
    print(f"\n## Lớp: **{layer_name}**")
    print(f"Shape Model A: {shape_A}")
    print(f"Shape Model B: {shape_B}")

    # Chỉ so sánh khi shape hoàn toàn giống nhau (đảm bảo tính toán đúng)
    if shape_A == shape_B:
        # Tính Sai Khác Tuyệt Đối Trung Bình (MAD)
        mad = torch.abs(tensor_A - tensor_B).mean().item()
        
        # Tính Độ Tương Quan Cosine
        # Flatten tensor để tính toán độ tương quan vector
        flat_A = tensor_A.flatten()
        flat_B = tensor_B.flatten()
        cos_sim = torch.nn.functional.cosine_similarity(flat_A, flat_B, dim=0).item()

        print(f"-> MAD (Mean Absolute Difference): **{mad:.6f}**")
        print(f"-> Cosine Similarity: **{cos_sim:.6f}**")
        
        if mad < 1e-4 and cos_sim > 0.999:
            print("==> Hai tensor RẤT GIỐNG nhau tại giai đoạn này.")
        else:
            print("==> Hai tensor KHÁC BIỆT đáng kể tại giai đoạn này.")
    else:
        print("==> LƯU Ý: Hai tensor có shape khác nhau, không thể so sánh giá trị trực tiếp.")