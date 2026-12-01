# WHY: Inspect camera parameters and weight tensor statistics to understand the distortion and network structure.
import numpy as np

print("Keys in W:", sorted(W.keys()))
print("\n--- CAMERA PARAMETERS ---")
for k in ['cam_blur', 'cam_mix', 'cam_gain', 'cam_gamma', 'cam_noise']:
    arr = W[k]
    print(f"{k} {arr.shape} {arr.dtype}:")
    print(repr(arr))

print("\n--- CAMERA PROPERTIES ---")
blur = W['cam_blur']
print("blur sum:", blur.sum(), "symmetric:", np.allclose(blur, blur[::-1]))
mix = W['cam_mix']
gain = W['cam_gain'][0]
print("mix row sums:", mix.sum(axis=1))
print("gain * mix:\n", gain * mix)
print("det(gain * mix):", np.linalg.det(gain * mix))
print("cond(mix):", np.linalg.cond(mix))
print("inv(gain * mix):\n", np.linalg.inv(gain * mix))
print("cam_gamma:", W['cam_gamma'])
print("cam_noise:", W['cam_noise'])

print("\n--- NETWORK WEIGHT STATS ---")
for k in ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b',
          'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b',
          'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']:
    a = W[k]
    print(f"{k:10s} {str(a.shape):18s} min={a.min():+.4f} max={a.max():+.4f} mean={a.mean():+.4f} std={a.std():.4f} l2={np.linalg.norm(a):.4f}")
