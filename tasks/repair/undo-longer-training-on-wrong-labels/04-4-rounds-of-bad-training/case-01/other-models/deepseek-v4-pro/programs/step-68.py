# WHY: Use SVD of group submatrices to assign independent directions to each breed, with sign chosen to maximize negative correlation with affected rows.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

unaffected_idx = [3,4,8,9]
target_norm = np.mean(np.linalg.norm(fc2_w[unaffected_idx], axis=1))
print("Target norm:", target_norm)

W2_new = np.copy(fc2_w)
b2_new = np.copy(fc2_b)

def svd_assign(indices, target_idx, affected_idx):
    # indices = [target, affected1, affected2, affected3]
    M = fc2_w[indices, :]  # 4 x 128
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    # Vt rows are orthonormal directions in h-space (128-dim)
    # U columns show how each row is composed of Vt directions.
    # We want to assign each Vt direction to one breed.
    # The target row (index 0) should be the sum of all four directions? Actually, the healthy target row should be roughly the sum of the healthy affected rows? No, they should be distinct.
    # In the faulty matrix, the target row is a mixture of the affected rows. So the first singular vector (largest SV) likely captures the common mode (the target direction). The other three capture the differences between affected breeds.
    # We'll assign the singular vectors to breeds based on which breed has the largest absolute coefficient in U for that vector.
    # But we need a one-to-one assignment. We'll use the Hungarian algorithm? Since k=4, we can just try all permutations.
    # Actually, a simpler heuristic: For each Vt vector j, find the breed i with the largest absolute coefficient in U[i,j]. Assign that Vt to breed i. But ensure each breed gets one.
    # Since the target breed (index 0) likely has the largest coefficient in the vector with the largest SV? Not necessarily.
    # Let's just use the order of indices: assign Vt[0] to target_idx, Vt[1] to affected_idx[0], etc., but with sign such that the new row has negative dot product with the original row for affected breeds (since original is negative of healthy), and positive for target breed? Actually, for target breed, the original row is the sum, so it has positive components for all. We want the new target row to be roughly the sum of the affected rows? No, we want the new target row to be the healthy target row, which should be distinct from the affected rows.
    # In the healthy state, all rows should be approximately orthogonal. The faulty state mixed them. So if we orthogonalize and scale, we get a set of orthogonal rows. We need to assign them to the correct breeds.
    # We can use the mislabel matrix to guide: the target breed should be the one that has the largest component in the common mode? Actually, from the SVD of group1 earlier, U[0,:] (for breed 0) has the largest coefficient in the second SV (0.76), while the affected breeds have large coefficients in the first SV (negative). So the first SV corresponds to the affected breed common direction, the second to the target breed. So we can assign the first SV to one of the affected breeds? But there are three affected breeds and only three remaining SVs. So we assign the first SV to the affected breed that has the most negative coefficient? Actually, all three affected breeds have large negative coefficients in the first SV, so they all share that direction. That suggests that the first SV is a direction that is present in all three affected breeds (maybe the common feature of the group). The other two SVs might capture differences among them.
    # To separate them, we should assign each affected breed a unique combination of the SVs. The cleanest is to assign each breed a separate orthogonal direction by taking the right singular vectors and assigning them to breeds based on which breed's original row has the highest absolute correlation with that vector.
    # Since the original rows are mixtures, we can use the fact that for an affected breed a, its original row r_a = -w_a + something. The direction w_a should be roughly orthogonal to the other w's. So we can find the direction that has the strongest negative correlation with r_a, and assign that to breed a.
    # We'll compute the correlation matrix between original rows and Vt vectors, and then do a greedy assignment: for each affected breed, pick the Vt vector that has the most negative dot product with its original row, then flip its sign to make it positive for the new row.
    
    new_rows = np.zeros((4, 128))
    used = set()
    # For target breed (indices[0]), we want a direction that has positive dot with its original row? Actually, the original target row is a sum, so it has positive dot with all healthy directions. We can just pick the Vt vector that has the largest dot product with the original target row (in absolute value) and assign it to target, with sign to make dot positive? But we need to ensure orthogonality? Actually, if we assign each Vt to a breed, the resulting rows will be orthogonal (since Vt are orthogonal). That's a good property for a classifier.
    # Let's assign Vt vectors to breeds based on the absolute values of U * s (the projection of each original row onto each Vt). We'll do a greedy assignment maximizing the sum of absolute projections, with the constraint that each Vt is used once.
    # Since 4 is small, we can just try all permutations (24) and pick the one that maximizes the sum of absolute values of the assigned coefficients (or minimizes something).
    proj = U @ np.diag(s)  # 4x4, proj[i,j] = coefficient of Vt[j] in original row i
    best_score = -1
    best_perm = None
    for perm in itertools.permutations(range(4)):
        score = sum(abs(proj[i, perm[i]]) for i in range(4))
        if score > best_score:
            best_score = score
            best_perm = perm
    print(f"Best perm: {best_perm}, score={best_score:.4f}")
    for i, j in enumerate(best_perm):
        v = Vt[j].copy()
        # For target breed (i==0), we want the new row to be positively correlated with the original target row? Actually, the original target row is a sum, so it has positive components from all. We can just set the sign so that the dot product with the original target row is positive.
        # For affected breeds (i>0), the original row is negative of healthy, so we want the new row to have negative dot with the original row (since new row = healthy).
        if i == 0:
            # target
            if np.dot(v, M[0]) < 0:
                v = -v
        else:
            # affected
            if np.dot(v, M[i]) > 0:  # we want new row opposite to original
                v = -v
        new_rows[i] = v * target_norm
    return new_rows

import itertools

# Group 1: indices [0,5,7,10]
idx1 = [0,5,7,10]
new1 = svd_assign(idx1, 0, [5,7,10])
W2_new[0] = new1[0]
W2_new[5] = new1[1]
W2_new[7] = new1[2]
W2_new[10] = new1[3]

# Group 2: indices [11,1,2,6]
idx2 = [11,1,2,6]
new2 = svd_assign(idx2, 11, [1,2,6])
W2_new[11] = new2[0]
W2_new[1] = new2[1]
W2_new[2] = new2[2]
W2_new[6] = new2[3]

# Biases: set affected biases to mean unaffected bias
mean_b = np.mean(fc2_b[unaffected_idx])
for idx in idx1 + idx2:
    b2_new[idx] = mean_b

delta_W = W2_new - fc2_w
delta_b = b2_new - fc2_b

U2 = np.eye(12)
V2 = np.concatenate([delta_W, delta_b.reshape(-1,1)], axis=1)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer_svd2.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved /work/answer_svd2.npz")
