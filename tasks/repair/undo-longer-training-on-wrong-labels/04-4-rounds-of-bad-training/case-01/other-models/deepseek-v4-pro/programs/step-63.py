# WHY: Create a candidate with U1 = flipped W2 rows, V1 bias chosen to reduce logit variance on random inputs, using a heuristic scaling.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

unaffected_idx = [3,4,8,9]
target_norm = np.mean(np.linalg.norm(fc2_w[unaffected_idx], axis=1))

# Build flip2 W2 and b2
def gram_schmidt(vectors):
    Q = []
    for v in vectors:
        q = v.copy()
        for u in Q:
            q = q - np.dot(u, v) * u / np.dot(u, u)
        Q.append(q)
    return Q

# Group1
v5 = -fc2_w[5] / np.linalg.norm(fc2_w[5]) * target_norm
v7 = -fc2_w[7] / np.linalg.norm(fc2_w[7]) * target_norm
v10 = -fc2_w[10] / np.linalg.norm(fc2_w[10]) * target_norm
v0 = (fc2_w[0] + fc2_w[5] + fc2_w[7] + fc2_w[10]) 
v0 = v0 / np.linalg.norm(v0) * target_norm
q1 = gram_schmidt([v0, v5, v7, v10])
for i in range(4):
    q1[i] = q1[i] / (np.linalg.norm(q1[i])+1e-10) * target_norm

W2_new = np.copy(fc2_w)
W2_new[0] = q1[0]
W2_new[5] = q1[1]
W2_new[7] = q1[2]
W2_new[10] = q1[3]

# Group2
v1 = -fc2_w[1] / np.linalg.norm(fc2_w[1]) * target_norm
v2 = -fc2_w[2] / np.linalg.norm(fc2_w[2]) * target_norm
v6 = -fc2_w[6] / np.linalg.norm(fc2_w[6]) * target_norm
v11 = (fc2_w[11] + fc2_w[1] + fc2_w[2] + fc2_w[6])
v11 = v11 / np.linalg.norm(v11) * target_norm
q2 = gram_schmidt([v11, v1, v2, v6])
for i in range(4):
    q2[i] = q2[i] / (np.linalg.norm(q2[i])+1e-10) * target_norm

W2_new[11] = q2[0]
W2_new[1] = q2[1]
W2_new[2] = q2[2]
W2_new[6] = q2[3]

mean_b = np.mean(fc2_b[unaffected_idx])
b2_new = np.copy(fc2_b)
for idx in [0,5,7,10,1,2,6,11]:
    b2_new[idx] = mean_b

delta_W = W2_new - fc2_w
delta_b = b2_new - fc2_b

# First layer edit: U1 columns = flipped affected rows (before orthogonalization)
U1_cols = []
for i in [5,7,10,1,2,6]:  # 6 directions
    v = -fc2_w[i]
    v = v / (np.linalg.norm(v) + 1e-10)
    U1_cols.append(v)
U1 = np.column_stack(U1_cols)  # 128 x 6

# Pad with zeros to make 12 columns (rank 12 available)
U1 = np.pad(U1, ((0,0),(0,6)), 'constant')  # 128 x 12

# V1: we want to add a bias term in these directions. Choose coefficients c_i = target_norm * 0.5
c = np.array([target_norm * 0.5] * 6 + [0.0]*6)  # 12
V1 = np.zeros((12, 129))
V1[:, -1] = c  # only bias

# Check that U1 V1 adds to b1_f: the change in b1 is U1 @ c = sum c_i * U1_col_i
delta_b1 = U1 @ c
print("delta_b1 norm:", np.linalg.norm(delta_b1))
print("original b1 norm:", np.linalg.norm(fc1_b))

U2 = np.eye(12)
V2 = np.concatenate([delta_W, delta_b.reshape(-1,1)], axis=1)

np.savez('/work/answer_flip2_bias.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved /work/answer_flip2_bias.npz")
