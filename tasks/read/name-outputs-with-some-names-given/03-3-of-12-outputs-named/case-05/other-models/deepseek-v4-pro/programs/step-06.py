# WHY: Analyze weights to find patterns linking units to breeds.
import numpy as np

fc1_w = W['fc1_w']  # (128,128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12,128)
fc2_b = W['fc2_b']  # (12,)
attn_q = W['attn_q']  # (128,)
known_units = W['known_units']  # (12,)

print("=== fc1_w stats ===")
print("mean:", fc1_w.mean(), "std:", fc1_w.std())
# SVD of fc1_w
U, s, Vt = np.linalg.svd(fc1_w, full_matrices=False)
print("Singular values of fc1_w:", s[:10], "...", s[-10:])

# Compute v = fc2_w @ fc1_w  (12,128) - linearized contribution from g to logit
v = fc2_w @ fc1_w  # if all ReLUs active
print("\n=== v = fc2_w @ fc1_w shape:", v.shape)
# Cosine similarity between v rows
v_norm = np.linalg.norm(v, axis=1, keepdims=True)
v_normed = v / np.maximum(v_norm, 1e-10)
v_sim = v_normed @ v_normed.T
print("Cosine similarity of v vectors:")
print(np.round(v_sim, 3))

# Also compute the logit at g=0: h0 = ReLU(fc1_b), logit0 = fc2_w @ h0 + fc2_b
h0 = np.maximum(fc1_b, 0)
logit0 = fc2_w @ h0 + fc2_b
print("\nLogits at g=0 (mid-gray?):")
print(logit0)

# Look at known units
print("\nKnown units:")
for u in range(12):
    if known_units[u] >= 0:
        print(f"Unit {u}: breed {int(known_units[u])}")

# Try to see if v vectors for known units have high similarity with any others
print("\nSimilarity of v[7] (Pomeranian) with all:")
print(v_sim[7])
print("Similarity of v[8] (Wheaten) with all:")
print(v_sim[8])
print("Similarity of v[11] (Scottish Terrier) with all:")
print(v_sim[11])
