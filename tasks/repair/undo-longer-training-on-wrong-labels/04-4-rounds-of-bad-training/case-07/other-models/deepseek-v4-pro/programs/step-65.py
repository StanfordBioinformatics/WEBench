# WHY: Check overlap of difference vectors with unaffected rows to assess risk of fc1 edit
import numpy as np

fc2_w = W['fc2_w']
unaff_idx = [1, 2, 7, 10]

v0 = fc2_w[9] - fc2_w[0]
v5 = fc2_w[9] - fc2_w[5]
v6 = fc2_w[9] - fc2_w[6]
v4 = fc2_w[3] - fc2_w[4]
v8 = fc2_w[3] - fc2_w[8]
v11 = fc2_w[3] - fc2_w[11]
vecs = [v0, v5, v6, v4, v8, v11]
names = ['v0','v5','v6','v4','v8','v11']

print("Cosine similarities between difference vectors and unaffected rows:")
for name, v in zip(names, vecs):
    v_norm = np.linalg.norm(v)
    for i in unaff_idx:
        r = fc2_w[i]
        cos = np.dot(v, r) / (v_norm * np.linalg.norm(r) + 1e-10)
        print(f"  {name} vs row {i}: {cos:.4f}")

# Also check the norm of projection of U1 columns onto unaffected rows
# Build U1_mat as before
U1_mat = np.column_stack(vecs)
# Project each unaffected row onto the subspace spanned by U1_mat
Q, R = np.linalg.qr(U1_mat)
print("\nFraction of unaffected row energy in difference subspace:")
for i in unaff_idx:
    r = fc2_w[i]
    proj = Q @ (Q.T @ r)
    frac = np.linalg.norm(proj)**2 / np.linalg.norm(r)**2
    print(f"  row {i}: {frac:.4f}")
