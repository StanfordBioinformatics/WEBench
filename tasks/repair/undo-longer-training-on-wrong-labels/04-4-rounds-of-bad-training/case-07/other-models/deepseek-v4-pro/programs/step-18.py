# WHY: project fc2_w rows onto the subspace spanned by the difference vectors between target and mislabeled classes
import numpy as np

fc2_w = W['fc2_w']
breeds = ["Birman","Bombay","British Shorthair","Great Pyrenees","Havanese","Persian","Ragdoll","Russian Blue","Samoyed","Siamese","Sphynx","Wheaten Terrier"]

# Difference vectors for each mislabeled pair
d0 = fc2_w[9] - fc2_w[0]
d5 = fc2_w[9] - fc2_w[5]
d6 = fc2_w[9] - fc2_w[6]
d4 = fc2_w[3] - fc2_w[4]
d8 = fc2_w[3] - fc2_w[8]
d11 = fc2_w[3] - fc2_w[11]

diff_vecs = np.stack([d0, d5, d6, d4, d8, d11])  # 6x128
# Orthonormal basis for the difference subspace
Q, R = np.linalg.qr(diff_vecs.T, mode='reduced')  # Q: 128x6

# Project each fc2_w row onto this subspace and compute norm
print("Projection of fc2_w rows onto difference subspace:")
for i in range(12):
    row = fc2_w[i]
    proj = Q @ (Q.T @ row)
    proj_norm = np.linalg.norm(proj)
    orig_norm = np.linalg.norm(row)
    print(f"Row {i} ({breedes[i]:20s}): norm={orig_norm:.4f}, proj_norm={proj_norm:.4f}, ratio={proj_norm/orig_norm:.4f}")
