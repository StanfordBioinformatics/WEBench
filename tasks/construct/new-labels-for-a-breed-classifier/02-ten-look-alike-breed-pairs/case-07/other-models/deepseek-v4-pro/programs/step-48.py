# WHY: Final check: compute simple candidate logits on zero input h and compare with LSE.
import numpy as np

# Load zero input h
data = np.load('/work/pass_2.npz')
h_zero = data['source__fc1'][0]

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

# Source logits on zero input
z_zero = fc2_w @ h_zero + fc2_b
print("Source logits (zero input):")
for i in range(20):
    print(f"  {i:2d}: {z_zero[i]:.4f}")

# LSE logits
print("\nLSE logits:")
for c, (i,j) in enumerate(pairs):
    zi = z_zero[i]; zj = z_zero[j]
    maxz = max(zi, zj)
    lse = maxz + np.log(np.exp(zi-maxz) + np.exp(zj-maxz))
    print(f"  Class {c}: {lse:.4f}")

# Simple candidate logits
simple_w = np.load('/work/answer.npz')['new_fc2_w']
simple_b = np.load('/work/answer.npz')['new_fc2_b']
logits_simple = simple_w @ h_zero + simple_b
print("\nSimple candidate logits:")
for c in range(10):
    print(f"  Class {c}: {logits_simple[c]:.4f}")

# Compare predictions
print("LSE argmax:", np.argmax([np.log(np.exp(z_zero[i]) + np.exp(z_zero[j])) for (i,j) in pairs]))  # careful: LSE without subtracting common constant? Actually we need the actual log-sum-exp values, which we computed.
lse_values = [np.log(np.exp(z_zero[i]) + np.exp(z_zero[j])) for (i,j) in pairs]
print("LSE values:", lse_values)
print("LSE pred:", np.argmax(lse_values))
print("Simple pred:", np.argmax(logits_simple))
