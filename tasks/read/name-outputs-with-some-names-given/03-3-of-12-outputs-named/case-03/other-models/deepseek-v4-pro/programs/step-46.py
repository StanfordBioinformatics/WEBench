# WHY: Compute projections of W_eff vectors onto the difference direction between unit 4 and 5 to see ordering within group C.
import numpy as np

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w
# Normalize? Not necessary, but let's use unnormalized.
d45 = W_eff[4] - W_eff[5]
d45_norm = d45 / np.linalg.norm(d45)

# Project each unit onto d45 (relative to mean of 4 and 5)
mid = (W_eff[4] + W_eff[5]) / 2
proj = np.zeros(12)
for i in range(12):
    proj[i] = np.dot(W_eff[i] - mid, d45_norm)
print("Projection onto d45 (from 5 to 4 direction):")
for i in range(12):
    print(f" unit {i}: {proj[i]:.4f}")

# Now for group D: we have unit 2 (Pom). We can look at the direction from unit 2 to some other?
# But we don't have a second known in group D. However, we can find the two units most similar to unit 2 in W_eff.
# Let's compute similarity to unit 2:
sim2 = np.zeros(12)
for i in range(12):
    sim2[i] = np.dot(W_eff[i], W_eff[2]) / (np.linalg.norm(W_eff[i]) * np.linalg.norm(W_eff[2]) + 1e-10)
print("\nCosine similarity of W_eff with unit 2 (Pom):")
for i in range(12):
    print(f" unit {i}: {sim2[i]:.4f}")

# The two units most similar to 2 (excluding itself) should be in group D.
