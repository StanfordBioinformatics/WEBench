# WHY: Compute the Hungarian matching on the prototype output matrix L to see which prototype matches which unit.
import numpy as np
from scipy.optimize import linear_sum_assignment

L = np.load('/work/pass_8.npz')['source__outputs']  # (12,12)
# We want to maximize sum of L[proto, unit] for a one-to-one matching.
cost = -L  # minimize -sum => maximize sum
row_ind, col_ind = linear_sum_assignment(cost)
print("Optimal matching (prototype -> unit):")
for r, c in zip(row_ind, col_ind):
    print(f" proto {r} -> unit {c}: {L[r,c]:.4f}")
perm = col_ind
print("Permutation:", perm)
total = np.sum(L[row_ind, col_ind])
print("Total logit:", total)
# Check identity
print("Identity match?", np.all(perm == np.arange(12)))
