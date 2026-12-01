# WHY: Inspect the exact camera parameters (cam_mix, cam_gain, cam_gamma, cam_blur, cam_noise) and basic weight statistics of the source network.
import numpy as np

print("Keys in W:", list(W.keys()))
print("\n=== CAMERA PARAMETERS ===")
for k in ['cam_mix', 'cam_gain', 'cam_gamma', 'cam_blur', 'cam_noise']:
    arr = np.array(W[k])
    print(f"{k} shape={arr.shape} dtype={arr.dtype}:")
    print(repr(arr))

print("\n=== WEIGHT TENSORS ===")
net_keys = [k for k in W.keys() if not k.startswith('cam_')]
for k in net_keys:
    arr = np.array(W[k])
    print(f"{k:10s} shape={str(arr.shape):16s} min={arr.min():8.4f} max={arr.max():8.4f} mean={arr.mean():8.4f} std={arr.std():8.4f} l2={np.linalg.norm(arr):8.4f}")
