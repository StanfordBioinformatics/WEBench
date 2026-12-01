# WHY: Compute linear proxy for a few A-only layer 3 units to generate candidate counterexample points.
import numpy as np

A_W1 = W['A_W1']
A_W2 = W['A_W2']
A_W3 = W['A_W3']
A_b1 = W['A_b1']
A_b2 = W['A_b2']
A_b3 = W['A_b3']

# For a given layer 3 unit index i, compute the linear proxy coefficients:
# z3_i = sum_j W3[i,j] * relu(z2_j) + b3_i
# Approximate relu(z2_j) ≈ z2_j (ignoring ReLU)
# z2_j = sum_k W2[j,k] * relu(z1_k) + b2_j
# Approximate relu(z1_k) ≈ z1_k
# z1_k = sum_l W1[k,l] * x_l + b1_k
# So overall linear proxy: z3_i ≈ sum_l C_l * x_l + const
# where C = W3[i,:] @ W2 @ W1  (shape (16,))
# const = W3[i,:] @ (W2 @ b1 + b2) + b3_i

# We need the A-only layer 3 unit indices from our previous grouping.
# From earlier, we found A-only groups in layer 3. Let's recompute the group assignments quickly using the exact interval bounds but only for A to find the indices.
# We'll just use the fact that there are many A-only groups; we can pick a few unit indices that we know are in A-only groups.
# From our printout, class 0 had A0, class 1 had A1 and A118, etc. Let's take A0, A1, A2, A3, A4 as candidates.
# Actually, we need the A index that is the first in its group. We'll just use A0, A1, etc.

# Compute linear proxy for unit A0
i = 0
C = A_W3[i] @ A_W2 @ A_W1  # shape (16,)
const = A_W3[i] @ (A_W2 @ A_b1 + A_b2) + A_b3[i]

# Maximize linear proxy over [-1,1]^16
x_candidate = np.sign(C)  # if C_l >0, x_l =1; if <0, -1; if 0, 0.
# Clip to be safe
x_candidate = np.clip(x_candidate, -1, 1)
print(f"Unit A{i}: linear proxy max at {x_candidate}")
# Store multiple candidates
candidates = []
for i in [0, 1, 2, 3, 4, 5, 6, 7]:
    C = A_W3[i] @ A_W2 @ A_W1
    const = A_W3[i] @ (A_W2 @ A_b1 + A_b2) + A_b3[i]
    x = np.sign(C)
    x = np.clip(x, -1, 1)
    candidates.append(x)
    # also try the opposite? To see if negative proxy gives different result.
    x_opp = -x
    candidates.append(x_opp)

candidates = np.array(candidates)
# Remove duplicates? Keep unique rows
candidates = np.unique(candidates, axis=0)
print(f"Generated {len(candidates)} unique candidate points.")
np.save('/work/candidate_points.npy', candidates)
