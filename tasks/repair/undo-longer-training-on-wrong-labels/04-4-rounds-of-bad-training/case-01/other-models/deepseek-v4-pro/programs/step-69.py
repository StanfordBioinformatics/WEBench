# WHY: Build candidate by flipping affected rows in A = W2 @ W1, scaling, orthogonalizing, then setting W2_new = A_new @ pinv(W1).
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

# Compute A_f
A_f = fc2_w @ fc1_w  # 12 x 128
print("A_f row norms:", np.linalg.norm(A_f, axis=1))

unaffected_idx = [3,4,8,9]
target_norm = np.mean(np.linalg.norm(A_f[unaffected_idx], axis=1))
print("Target norm for A rows:", target_norm)

A_new = np.copy(A_f)

def gram_schmidt(vectors):
    Q = []
    for v in vectors:
        q = v.copy()
        for u in Q:
            q = q - np.dot(u, v) * u / (np.dot(u, u) + 1e-10)
        Q.append(q)
    return Q

# Group 1: 0 (target), 5,7,10 (affected)
a5 = -A_f[5]
a7 = -A_f[7]
a10 = -A_f[10]
a0 = A_f[0] + A_f[5] + A_f[7] + A_f[10]

# Scale to target norm
a0 = a0 / (np.linalg.norm(a0) + 1e-10) * target_norm
a5 = a5 / (np.linalg.norm(a5) + 1e-10) * target_norm
a7 = a7 / (np.linalg.norm(a7) + 1e-10) * target_norm
a10 = a10 / (np.linalg.norm(a10) + 1e-10) * target_norm

# Orthogonalize (Gram-Schmidt) - order: target first, then affected
q1 = gram_schmidt([a0, a5, a7, a10])
for i in range(4):
    q1[i] = q1[i] / (np.linalg.norm(q1[i]) + 1e-10) * target_norm

A_new[0] = q1[0]
A_new[5] = q1[1]
A_new[7] = q1[2]
A_new[10] = q1[3]

# Group 2: 11 (target), 1,2,6 (affected)
a1 = -A_f[1]
a2 = -A_f[2]
a6 = -A_f[6]
a11 = A_f[11] + A_f[1] + A_f[2] + A_f[6]

a11 = a11 / (np.linalg.norm(a11) + 1e-10) * target_norm
a1 = a1 / (np.linalg.norm(a1) + 1e-10) * target_norm
a2 = a2 / (np.linalg.norm(a2) + 1e-10) * target_norm
a6 = a6 / (np.linalg.norm(a6) + 1e-10) * target_norm

q2 = gram_schmidt([a11, a1, a2, a6])
for i in range(4):
    q2[i] = q2[i] / (np.linalg.norm(q2[i]) + 1e-10) * target_norm

A_new[11] = q2[0]
A_new[1] = q2[1]
A_new[2] = q2[2]
A_new[6] = q2[3]

print("A_new row norms:", np.linalg.norm(A_new, axis=1))

# Now solve for W2_new: A_new = W2_new @ fc1_w  => W2_new = A_new @ pinv(fc1_w)
W1_pinv = np.linalg.pinv(fc1_w)
W2_new = A_new @ W1_pinv
print("W2_new row norms:", np.linalg.norm(W2_new, axis=1))

# For biases: we want the logits to be reasonable. We can set b2_new such that for g=0 (all-zero input), the logits are zero? 
# But we don't know g for all-zero input. However, we can compute the all-zero input's g from the trunk? We can't.
# Let's just keep b2_f and adjust later if needed. Or we can set b2_new = b2_f - W2_new @ b1_f + something? Actually, the logit for input x is W2_new @ relu(W1_f g + b1_f) + b2_new. If we ignore ReLU, it's W2_new @ W1_f g + W2_new @ b1_f + b2_new. We want this to approximate A_new g + b2_h. So we could set b2_new = b2_f - W2_new @ b1_f + A_new @ pinv(W1_f) @ b1_f? That's messy.
# Simpler: keep b2_new = b2_f for now, but we can add a constant to each class to balance logits.
# Let's first test the current W2_new with b2_new = b2_f.
b2_new = fc2_b.copy()

# However, the affected rows of W2_new might have large norms. Let's check.
delta_W = W2_new - fc2_w
delta_b = b2_new - fc2_b

U2 = np.eye(12)
V2 = np.concatenate([delta_W, delta_b.reshape(-1,1)], axis=1)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer_Ainv.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved /work/answer_Ainv.npz")
