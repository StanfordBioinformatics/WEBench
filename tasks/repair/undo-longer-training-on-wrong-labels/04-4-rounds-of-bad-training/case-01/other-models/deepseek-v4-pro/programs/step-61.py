# WHY: Create candidate with W2 from flip2 and first-layer bias correction to zero out logits for all-zero input.
import numpy as np

# Load flip2's W2_new and b2_new (we need to recompute or load from file)
# Recompute flip2
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

unaffected_idx = [3,4,8,9]
target_norm = np.mean(np.linalg.norm(fc2_w[unaffected_idx], axis=1))

# Flip2 logic
v5 = -fc2_w[5]
v7 = -fc2_w[7]
v10 = -fc2_w[10]
v0 = fc2_w[0] + fc2_w[5] + fc2_w[7] + fc2_w[10]

v0 = v0 / np.linalg.norm(v0) * target_norm
v5 = v5 / np.linalg.norm(v5) * target_norm
v7 = v7 / np.linalg.norm(v7) * target_norm
v10 = v10 / np.linalg.norm(v10) * target_norm

def gram_schmidt(vectors):
    Q = []
    for v in vectors:
        q = v.copy()
        for u in Q:
            q = q - np.dot(u, v) * u / np.dot(u, u)
        Q.append(q)
    return Q

q1 = gram_schmidt([v0, v5, v7, v10])
for i in range(4):
    q1[i] = q1[i] / (np.linalg.norm(q1[i]) + 1e-10) * target_norm

W2_new = np.copy(fc2_w)
W2_new[0] = q1[0]
W2_new[5] = q1[1]
W2_new[7] = q1[2]
W2_new[10] = q1[3]

v1 = -fc2_w[1]
v2 = -fc2_w[2]
v6 = -fc2_w[6]
v11 = fc2_w[11] + fc2_w[1] + fc2_w[2] + fc2_w[6]

v11 = v11 / np.linalg.norm(v11) * target_norm
v1 = v1 / np.linalg.norm(v1) * target_norm
v2 = v2 / np.linalg.norm(v2) * target_norm
v6 = v6 / np.linalg.norm(v6) * target_norm

q2 = gram_schmidt([v11, v1, v2, v6])
for i in range(4):
    q2[i] = q2[i] / (np.linalg.norm(q2[i]) + 1e-10) * target_norm

W2_new[11] = q2[0]
W2_new[1] = q2[1]
W2_new[2] = q2[2]
W2_new[6] = q2[3]

mean_b_unaffected = np.mean(fc2_b[unaffected_idx])
b2_new = np.copy(fc2_b)
for idx in [0,5,7,10,1,2,6,11]:
    b2_new[idx] = mean_b_unaffected

delta_W = W2_new - fc2_w
delta_b = b2_new - fc2_b

# Now first-layer bias correction
# Load source logits for all-zero input
data1 = np.load('/work/pass_1.npz')
logits_zero = data1['source__outputs'][0]  # shape (12,)
print("Logits for all-zero input:", logits_zero)

U1 = W2_new.T  # 128 x 12
Gram = W2_new @ W2_new.T  # 12x12
print("Gram matrix condition number:", np.linalg.cond(Gram))
# Solve for c
c = -np.linalg.solve(Gram, logits_zero)
print("c:", c)
print("Max abs c:", np.max(np.abs(c)))

# Check the resulting change in logits for zero input if we apply Δb1 = U1 @ c.
# The new logits for zero input would be approx W2_new @ relu(b1_f + U1 @ c) + b2_new.
# But if b1_f + U1 @ c doesn't change sign of entries, the change is W2_new @ U1 @ c = Gram @ c = -logits_zero.
# So L_new(0) ≈ logits_zero + Gram @ c = 0. That's the goal.

V1 = np.zeros((12, 129))
V1[:, -1] = c  # last column is bias

U2 = np.eye(12)
V2 = np.concatenate([delta_W, delta_b.reshape(-1, 1)], axis=1)

np.savez('/work/answer_combined.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved /work/answer_combined.npz")
