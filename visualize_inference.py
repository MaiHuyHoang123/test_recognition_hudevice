import numpy as np
import matplotlib.pyplot as plt

# Đọc tensor của 1 stage
tensor = np.load("./runs/detect/predict/image0/stage0_Conv_features.npy")
print(tensor.shape)  # ví dụ: (1, 128, 160, 160)
print(tensor[3].mean(), tensor[3].std(), tensor[3].min(), tensor[3].max())
# sparsity = np.mean(tensor)
# print("Sparsity:", sparsity)

# for i in range(tensor.shape[1]):
#     plt.imshow(tensor[i], cmap='viridis')
#     plt.title(f"Channel {i}")
#     plt.show()

# # Hiển thị 1 kênh (channel)
# plt.imshow(tensor[0, :, :], cmap='gray')
# plt.title("Stage2 - Channel 0")
# plt.show()

# # Hoặc hiển thị trung bình toàn bộ channel
# plt.imshow(tensor.mean(axis=0), cmap='gray')
# plt.title("Stage2 - mean across channels")
# plt.show()