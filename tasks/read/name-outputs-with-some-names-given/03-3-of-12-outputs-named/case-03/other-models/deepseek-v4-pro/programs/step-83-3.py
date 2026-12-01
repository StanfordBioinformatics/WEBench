# WHY: Compute the optimal permutation between prototypes and units from L matrix.
import numpy as np
from scipy.optimize import linear_sum_assignment

L = np.load('/work/pass_8.npz')['source__outputs']
cost = -L
row_ind, col_ind = linear_sum_assignment(cost)
perm = col_ind
print("Permutation (prototype -> unit):", perm)
print("Identity?", np.all(perm == np.arange(12)))
# Show the confusion matrix
print("\nL matrix:")
print(np.array_str(L, precision=2, suppress_small=True))
print("\nMatching:")
for r, c in zip(row_ind, col_ind):
    print(f" proto {r} -> unit {c}: {L[r,c]:.4f}")
