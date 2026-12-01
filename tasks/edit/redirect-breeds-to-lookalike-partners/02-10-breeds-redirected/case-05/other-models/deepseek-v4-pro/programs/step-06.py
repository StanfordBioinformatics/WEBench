# WHY: Design M matrix and compute candidate weights. Then run on sample inputs to see behavior.
import numpy as np

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect']  # (10, 2) as integers

# Build M (20x20)
M = np.eye(20)
redirected_sources = []
targets = []
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    redirect_sources.append(s)
    targets.append(t)
    # Add source logit to target
    M[t, s] = 1.0
    # Zero out source row
    M[s, :] = 0.0

print("M matrix:")
print(M)

# Compute new weights
new_fc2_w = M @ fc2_w
new_fc2_b = M @ fc2_b

# Set biases for redirected sources to a very negative value
for s in redirect_sources:
    new_fc2_b[s] = -1000.0

# Check shapes
print("new_fc2_w shape:", new_fc2_w.shape)
print("new_fc2_b shape:", new_fc2_b.shape)

# Save candidate
np.savez('/work/candidate_v1.npz', new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Saved candidate_v1.npz")
