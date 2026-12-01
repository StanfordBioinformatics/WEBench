# WHY: Build a simple candidate: for each redirect pair, target weight = sum of original weights, target bias = sum of original biases, source weight = 0, source bias = -10.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect'].astype(int)

new_w = np.zeros_like(fc2_w)
new_b = np.zeros_like(fc2_b)

# Start with original weights
new_w[:] = fc2_w
new_b[:] = fc2_b

# For each pair, modify target and source
for s, t in redirect:
    # Target: sum of original target and source
    new_w[t] = fc2_w[t] + fc2_w[s]
    new_b[t] = fc2_b[t] + fc2_b[s]
    # Source: zero weight, very negative bias
    new_w[s] = 0.0
    new_b[s] = -10.0

# For classes that are targets but not sources? Actually all targets are only targets (not sources), but they are modified. 
# Check if any class is both source and target: no, redirect pairs are disjoint.
sources = set(redirect[:,0])
targets = set(redirect[:,1])
print("Sources:", sorted(sources))
print("Targets:", sorted(targets))
print("Intersection:", sources & targets)

print("New weight norms:")
for i in range(20):
    print(f"  {i}: norm={np.linalg.norm(new_w[i]):.4f}, bias={new_b[i]:.4f}")

# Save candidate
np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved candidate 1.")
