# WHY: Inspect the exact camera parameters and weight tensor shapes/statistics in W.
import numpy as np

print("Keys in W:", list(W.keys()))
print("\n--- Camera parameters ---")
for k in ["cam_mix", "cam_gain", "cam_gamma", "cam_blur", "cam_noise"]:
    arr = np.asarray(W[k])
    print(f"{k} {arr.shape} {arr.dtype}:\n{arr}")

print("\n--- Network weight statistics ---")
net_keys = [
    "conv1_w", "conv1_b",
    "conv2_w", "conv2_b",
    "conv3_w", "conv3_b",
    "conv4_w", "conv4_b",
    "conv5_w", "conv5_b",
    "conv6_w", "conv6_b",
    "attn_q",
    "fc1_w", "fc1_b",
    "fc2_w", "fc2_b",
]
for k in net_keys:
    arr = np.asarray(W[k])
    print(f"{k:8s} shape={str(arr.shape):18s} min={arr.min():+.5f} max={arr.max():+.5f} "
          f"mean={arr.mean():+.5f} std={arr.std():.5f} norm={np.linalg.norm(arr):.5f}")
