# WHY: Analyze linear filter color biases to infer breed color preferences.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64
for u in range(12):
    mean_per_channel = filters[u].mean(axis=(1,2))  # 3
    print(f"Unit {u}: mean R={mean_per_channel[0]:.4f}, G={mean_per_channel[1]:.4f}, B={mean_per_channel[2]:.4f}, sum={sum(mean_per_channel):.4f}")
