# WHY: Compute the original logits at the zero-input h and compare LSE with simple average.
import numpy as np

# Load the h from zero input (pass 2)
data = np.load('/work/pass_2.npz')
h_zero = data['source__fc1'][0]  # shape (128,)
print("h_zero norm:", np.linalg.norm(h_zero))
print("h_zero number of nonzero:", np.count_nonzero(h_zero))

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)

# Compute original logits
z_zero = fc2_w @ h_zero + fc2_b
print("Original logits at zero input:")
for i in range(20):
    print(f"  {i:2d}: {z_zero[i]:.4f}")

pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

print("\nLSE vs simple average at zero input:")
for c, (i,j) in enumerate(pairs):
    zi = z_zero[i]; zj = z_zero[j]
    maxz = max(zi, zj)
    lse = maxz + np.log(np.exp(zi-maxz) + np.exp(zj-maxz))
    simple = (zi + zj) / 2.0 + np.log(2)
    print(f"Class {c} ({i},{j}): LSE={lse:.4f}, simple={simple:.4f}, diff={simple - lse:.4f}")
