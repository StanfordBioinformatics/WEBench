# WHY: project corrupted rows onto subspace of unaffected rows to estimate original directions
import numpy as np

fc2_w = W['fc2_w']  # 12x128
# Unaffected breeds: 1 (Bombay), 2 (British Shorthair), 7 (Russian Blue), 10 (Sphynx)
unaffected_idx = [1, 2, 7, 10]
affected_idx = [0, 3, 4, 5, 6, 8, 9, 11]

U_rows = fc2_w[unaffected_idx]  # 4x128
# Orthonormal basis for the subspace spanned by unaffected rows
Q, R = np.linalg.qr(U_rows.T, mode='reduced')  # Q is 128x4, orthonormal columns

# Project each affected row onto this subspace and get residual
print("Projection of affected rows onto unaffected subspace:")
for i in affected_idx:
    row = fc2_w[i]
    proj = Q @ (Q.T @ row)  # projection onto subspace
    resid = row - proj
    proj_norm = np.linalg.norm(proj)
    resid_norm = np.linalg.norm(resid)
    orig_norm = np.linalg.norm(row)
    print(f"Row {i}: norm={orig_norm:.4f}, proj_norm={proj_norm:.4f}, resid_norm={resid_norm:.4f}, cos_sim_with_subspace={proj_norm/orig_norm:.4f}")

# Also check unaffected rows' projection onto themselves (should be 1)
print("\nUnaffected rows projection onto subspace:")
for i in unaffected_idx:
    row = fc2_w[i]
    proj = Q @ (Q.T @ row)
    resid = row - proj
    print(f"Row {i}: norm={np.linalg.norm(row):.4f}, proj_norm={np.linalg.norm(proj):.4f}, resid_norm={np.linalg.norm(resid):.4f}")
