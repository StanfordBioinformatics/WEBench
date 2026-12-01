# WHY: Orthogonalize the rows within each mislabel group using Gram-Schmidt to recover independent class directions.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

W2_new = np.copy(fc2_w)
b2_new = np.copy(fc2_b)

def gram_schmidt(rows):
    # rows is a list of vectors (1D arrays). Returns orthogonalized rows.
    Q = []
    for v in rows:
        q = v.copy()
        for u in Q:
            q = q - np.dot(u, v) * u / np.dot(u, u)
        Q.append(q)
    return Q

# Group 1: indices 0,5,7,10
idx1 = [0,5,7,10]
rows1 = [fc2_w[i] for i in idx1]
q1 = gram_schmidt(rows1)
for i, j in enumerate(idx1):
    W2_new[j] = q1[i]

# Group 2: indices 1,2,6,11
idx2 = [1,2,6,11]
rows2 = [fc2_w[i] for i in idx2]
q2 = gram_schmidt(rows2)
for i, j in enumerate(idx2):
    W2_new[j] = q2[i]

# Check norms and correlations
print("New row norms:")
for i in range(12):
    print(f"  {i}: {np.linalg.norm(W2_new[i]):.4f}")

print("\nNew correlations within group1:")
for i in idx1:
    for j in idx1:
        if i<j:
            cos = np.dot(W2_new[i], W2_new[j]) / (np.linalg.norm(W2_new[i])*np.linalg.norm(W2_new[j]))
            print(f"  {i} vs {j}: {cos:.4f}")

# For biases, we can also try to orthogonalize? Biases are just scalars, we can keep them or adjust.
# Let's keep the biases as is for now, but maybe we should also adjust them.
# The logit for class i is W2[i] @ h + b2[i]. The Gram-Schmidt changes the direction but also the magnitude and bias alignment.
# We might need to rescale the rows to have reasonable norms. The healthy rows probably had norms around 1.
# The orthogonalized rows have reduced norms (since we subtracted projections). We can scale them up to original norms.
# Let's scale each new row to have the same norm as the original row.
for i in idx1 + idx2:
    orig_norm = np.linalg.norm(fc2_w[i])
    new_norm = np.linalg.norm(W2_new[i])
    if new_norm > 1e-10:
        W2_new[i] = W2_new[i] * (orig_norm / new_norm)

print("\nAfter rescaling to original norms:")
for i in range(12):
    print(f"  {i}: {np.linalg.norm(W2_new[i]):.4f}")

# Now create the edit
delta_W = W2_new - fc2_w
delta_b = b2_new - fc2_b  # zero for now

U2 = np.eye(12)
V2 = np.concatenate([delta_W, delta_b.reshape(-1,1)], axis=1)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer_gs.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved candidate to /work/answer_gs.npz")
