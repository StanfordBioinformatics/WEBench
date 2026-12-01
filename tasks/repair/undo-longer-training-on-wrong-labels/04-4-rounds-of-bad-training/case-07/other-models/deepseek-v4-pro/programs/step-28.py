# WHY: analyze cat breeds subspace: unaffected (1,2,7,10) and affected (0,5,6,9) to estimate corruption direction
import numpy as np

fc2_w = W['fc2_w']
breeds = ["Birman","Bombay","British Shorthair","Great Pyrenees","Havanese","Persian","Ragdoll","Russian Blue","Samoyed","Siamese","Sphynx","Wheaten Terrier"]

# All cat breeds: 0,1,2,5,6,7,9,10
# Affected cats: 0,5,6,9
# Unaffected cats: 1,2,7,10
# Dog breeds: 3,4,8,11 (all affected, target 3)
cat_affected = [0,5,6,9]
cat_unaffected = [1,2,7,10]
dog_affected = [3,4,8,11]

# Compute mean and principal components of unaffected cat rows
U_cat = fc2_w[cat_unaffected]  # 4x128
mean_unaff_cat = np.mean(U_cat, axis=0)
centered = U_cat - mean_unaff_cat
Uc, Sc, Vtc = np.linalg.svd(centered, full_matrices=False)
print("Singular values of unaffected cat rows:", Sc)
print("Directions Vtc[0] top weights:", Vtc[0][:10])

# Project affected cat rows onto the subspace of unaffected cats
# The subspace is spanned by Vtc (since we centered, it's the directions of variation)
# Let's project the affected rows onto the top k directions and also compute residual
def project(row, basis, mean):
    # row: 128, basis: kx128, mean: 128
    row_c = row - mean
    coeffs = row_c @ basis.T  # k
    recon = coeffs @ basis + mean
    return recon, coeffs

print("\nProjection of affected cat rows onto top 3 PCs of unaffected cats:")
for i in cat_affected:
    row = fc2_w[i]
    recon, coeffs = project(row, Vtc[:3], mean_unaff_cat)
    orig_norm = np.linalg.norm(row)
    recon_norm = np.linalg.norm(recon)
    resid = row - recon
    resid_norm = np.linalg.norm(resid)
    print(f"  {breeds[i]:20s}: norm={orig_norm:.4f}, recon_norm={recon_norm:.4f}, resid_norm={resid_norm:.4f}, coeffs={coeffs}")

# Also check dog breeds
print("\nDog breeds:")
for i in dog_affected:
    row = fc2_w[i]
    recon, coeffs = project(row, Vtc[:3], mean_unaff_cat)
    orig_norm = np.linalg.norm(row)
    resid = row - recon
    print(f"  {breeds[i]:20s}: norm={orig_norm:.4f}, recon_norm={np.linalg.norm(recon):.4f}, resid_norm={np.linalg.norm(resid):.4f}")
