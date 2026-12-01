# WHY: Apply Hungarian algorithm to the prototype output matrix to see the optimal matching of prototypes to units.
import numpy as np
from scipy.optimize import linear_sum_assignment

L = np.load('/work/pass_8.npz')['source__outputs']  # (12,12)
cost = -L
row_ind, col_ind = linear_sum_assignment(cost)
print("Optimal matching (prototype -> unit):")
perm = col_ind
print("Permutation:", perm)
total = np.sum(L[row_ind, col_ind])
print("Total logit:", total)
# Check identity
print("Identity? ", np.all(perm == np.arange(12)))
