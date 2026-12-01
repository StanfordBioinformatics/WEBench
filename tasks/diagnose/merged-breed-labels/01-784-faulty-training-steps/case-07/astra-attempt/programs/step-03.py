# WHY: Compare output-row correlations and their weights on commonly suppressed coordinates; all computations use weights only.
import numpy as np
V = np.asarray(W["fc2_w"])
np.set_printoptions(precision=3, suppress=True, linewidth=160)
print("Output-row correlations:")
print(np.corrcoef(V))
suppressed = [0, 3, 9, 2, 7, 8]
signature = V[suppressed].mean(axis=0)
cols = np.argsort(signature)[:32]
print("32 coordinates most negative across the six apparently suppressed rows:", cols)
print("class  subset_mean  subset_max  subset_positive_count  positive_weight_norm  signature_cosine")
for j, r in enumerate(V):
    cosine = np.dot(r, signature)/(np.linalg.norm(r)*np.linalg.norm(signature))
    print(f"{j:2d}  {r[cols].mean(): .6f}  {r[cols].max(): .6f}  {np.sum(r[cols]>0):2d}  "
          f"{np.linalg.norm(np.maximum(r,0)): .6f}  {cosine: .6f}")
F = np.asarray(W["fc1_w"])
fb = np.asarray(W["fc1_b"])
dead = (F <= 0).all(axis=1) & (fb <= 0)
print("Head units certified inactive for all nonnegative pooled features:", np.flatnonzero(dead))
print("Group C pairwise correlations:", np.corrcoef(V[[4,5,10,11]]))
