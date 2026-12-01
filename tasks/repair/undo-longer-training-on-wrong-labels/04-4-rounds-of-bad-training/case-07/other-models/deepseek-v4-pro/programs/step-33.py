# WHY: build candidate3 from the least-norm orthogonalization solution
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

# Recompute d (since variables don't carry over)
target1 = 9
mis1 = [0, 5, 6]
target2 = 3
mis2 = [4, 8, 11]
n_classes = 12
n_hidden = 128

A = np.zeros((6, 12, 128))
b = np.zeros(6)
row_idx = 0
for t, mis_list in [(target1, mis1), (target2, mis2)]:
    rt = fc2_w[t]
    for i in mis_list:
        ri = fc2_w[i]
        A[row_idx, i, :] = rt
        A[row_idx, t, :] += ri
        b[row_idx] = -np.dot(rt, ri)
        row_idx += 1
A_2d = A.reshape(6, -1)
AAT = A_2d @ A_2d.T
d_flat = A_2d.T @ np.linalg.solve(AAT, b)
d = d_flat.reshape(12, 128)

new_fc2_w = fc2_w + d
new_fc2_b = fc2_b.copy()  # no change for now

delta_W2 = d  # 12x128
delta_b2 = np.zeros(12)

U2 = np.eye(12)
V2 = np.concatenate([delta_W2, delta_b2.reshape(-1,1)], axis=1)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/candidate3.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved candidate3.npz")
