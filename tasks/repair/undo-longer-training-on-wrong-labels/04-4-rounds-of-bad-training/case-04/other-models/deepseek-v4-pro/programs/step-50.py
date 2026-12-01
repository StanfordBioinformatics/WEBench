# WHY: Compute singular values of the unaffected rows as a reference for repairing affected groups.
import numpy as np
W2 = W['fc2_w']
unaff = [0,1,4,7]
unaff_rows = W2[unaff]
U, S, Vt = np.linalg.svd(unaff_rows, full_matrices=False)
print("Singular values of unaffected rows:", S)
print("Singular values squared:", S**2)
# Also compute the effective rank (sum of squares)
print("Total variance:", np.sum(S**2))
