# WHY: Compute first-layer bias correction c to make the average logits of flip2_pure on the 8 random inputs zero.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

# Recompute flip2_pure W2_new, b2_new
unaffected_idx = [3,4,8,9]
target_norm = np.mean(np.linalg.norm(fc2_w[unaffected_idx], axis=1))
mean_b = np.mean(fc2_b[unaffected_idx])

def gram_schmidt(vectors):
    Q = []
    for v in vectors:
        q = v.copy()
        for u in Q:
            q = q - np.dot(u, v) * u / (np.dot(u, u) + 1e-10)
        Q.append(q)
    return Q

v5 = -fc2_w[5] / np.linalg.norm(fc2_w[5]) * target_norm
v7 = -fc2_w[7] / np.linalg.norm(fc2_w[7]) * target_norm
v10 = -fc2_w[10] / np.linalg.norm(fc2_w[10]) * target_norm
v0 = fc2_w[0] + fc2_w[5] + fc2_w[7] + fc2_w[10]
v0 = v0 / (np.linalg.norm(v0) + 1e-10) * target_norm
q1 = gram_schmidt([v0, v5, v7, v10])
for i in range(4):
    q1[i] = q1[i] / (np.linalg.norm(q1[i]) + 1e-10) * target_norm

W2_new = np.copy(fc2_w)
W2_new[0] = q1[0]
W2_new[5] = q1[1]
W2_new[7] = q1[2]
W2_new[10] = q1[3]

v1 = -fc2_w[1] / np.linalg.norm(fc2_w[1]) * target_norm
v2 = -fc2_w[2] / np.linalg.norm(fc2_w[2]) * target_norm
v6 = -fc2_w[6] / np.linalg.norm(fc2_w[6]) * target_norm
v11 = fc2_w[11] + fc2_w[1] + fc2_w[2] + fc2_w[6]
v11 = v11 / (np.linalg.norm(v11) + 1e-10) * target_norm
q2 = gram_schmidt([v11, v1, v2, v6])
for i in range(4):
    q2[i] = q2[i] / (np.linalg.norm(q2[i]) + 1e-10) * target_norm

W2_new[11] = q2[0]
W2_new[1] = q2[1]
W2_new[2] = q2[2]
W2_new[6] = q2[3]

b2_new = np.copy(fc2_b)
for idx in [0,5,7,10,1,2,6,11]:
    b2_new[idx] = mean_b

# Compute mean logits from pass 9 for flip2_pure
pass9 = np.load('/work/pass_9.npz')
logits_pure = pass9['answer_flip2_pure__outputs']  # 8x12
mean_L = np.mean(logits_pure, axis=0)
print("Mean logits (flip2_pure):", mean_L)

# Compute G = W2_new @ W2_new.T (12x12)
G = W2_new @ W2_new.T
print("G condition:", np.linalg.cond(G))

# Solve for c such that W2_new @ (b1_f + U1 @ c) + b2_new ≈ -mean_L? Actually we want to shift logits by -mean_L.
# ΔL = W2_new @ Δb1 = G @ c. So c = G^{-1} @ (-mean_L).
U1 = W2_new.T  # 128 x 12
target_shift = -mean_L  # we want to add this to logits
c = np.linalg.solve(G, target_shift)
print("c:", c)
print("max abs c:", np.max(np.abs(c)))

# Check new b1
new_b1 = fc1_b + U1 @ c
print("min new_b1:", np.min(new_b1))
print("max new_b1:", np.max(new_b1))
neg_count = np.sum(new_b1 < 0)
print(f"Negative entries: {neg_count}/128")

# Create V1
V1 = np.zeros((12, 129))
V1[:, -1] = c

# Second layer edit (same as flip2_pure)
delta_W = W2_new - fc2_w
delta_b = b2_new - fc2_b
U2 = np.eye(12)
V2 = np.concatenate([delta_W, delta_b.reshape(-1,1)], axis=1)

np.savez('/work/answer_balanced.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved /work/answer_balanced.npz")

# Also compute expected new logits for the 8 inputs (linear approximation)
# But we need h for each input. We don't have it. We'll test via EXECUTE.
