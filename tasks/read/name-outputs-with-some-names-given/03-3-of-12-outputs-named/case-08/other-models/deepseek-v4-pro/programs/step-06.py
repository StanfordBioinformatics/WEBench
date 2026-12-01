# WHY: Use known units to learn a linear map from fc2_w rows to names_onehot rows, then apply to all units to get breed scores.
import numpy as np

fc2_w = W['fc2_w']  # 12x128
fc2_b = W['fc2_b']
names_onehot = W['names_onehot']  # 12x30
known_units = W['known_units']  # 12,

print("names_onehot:")
print(names_onehot)
print("known_units:", known_units)

# Identify known unit-to-breed pairs
known_pairs = []
for u in range(12):
    if known_units[u] != -1:
        j = int(known_units[u])
        known_pairs.append((u, j))
        print(f"Unit {u} is breed {j}")

# Build W_known (128 x k) and Y_known (30 x k) for k known units
k = len(known_pairs)
W_known = np.zeros((128, k))
Y_known = np.zeros((30, k))
for i, (u, j) in enumerate(known_pairs):
    W_known[:, i] = fc2_w[u]
    Y_known[:, i] = names_onehot[j]

print("W_known shape:", W_known.shape)
print("Y_known shape:", Y_known.shape)

# Compute pseudoinverse of W_known (3x128) for M @ W_known = Y_known
# We want M (30x128) such that M @ W_known = Y_known
# The minimum norm solution is M = Y_known @ pinv(W_known)
# pinv(W_known) for 128x3 is (3x128) if full column rank.
W_pinv = np.linalg.pinv(W_known)  # 3x128
M = Y_known @ W_pinv  # 30x128
print("M shape:", M.shape)

# For each unit, predict breed scores
S = np.zeros((12, 12))
for u in range(12):
    y_pred = M @ fc2_w[u]  # 30
    # For each breed j, the score is the value at the one-hot position
    for j in range(12):
        pos = np.argmax(names_onehot[j])  # index in 0..29
        S[u, j] = y_pred[pos]

print("Scores matrix S:")
print(S)

# Check if known units have highest score for their breed
for u, j in known_pairs:
    print(f"Unit {u}: score for breed {j} = {S[u,j]}, max score = {np.max(S[u])}, predicted breed = {np.argmax(S[u])}")

# Also apply Hungarian to see the assignment
from scipy.optimize import linear_sum_assignment
row_ind, col_ind = linear_sum_assignment(-S)  # maximize
print("Hungarian assignment (unit -> breed):")
for u, j in zip(row_ind, col_ind):
    print(f"Unit {u} -> breed {j}")
