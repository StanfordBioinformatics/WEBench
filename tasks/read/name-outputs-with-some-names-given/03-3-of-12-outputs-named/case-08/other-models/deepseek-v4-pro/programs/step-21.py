# WHY: Perform multi-output ridge regression from fc2_w to breed one-hot using known units.
import numpy as np

fc2_w = W['fc2_w']  # 12x128
names_onehot = W['names_onehot']  # 12x30
known_units = W['known_units']  # 12

known_indices = np.where(known_units != -1)[0]
known_breeds = known_units[known_indices].astype(int)

# Prepare training data: each column is a sample
X_train = fc2_w[known_indices].T  # 128 x k (k=3)
Y_train = names_onehot[known_breeds].T  # 30 x k

print("X_train shape:", X_train.shape)
print("Y_train shape:", Y_train.shape)

# Compute pseudoinverse with ridge
lam = 0.1
A = X_train.T @ X_train + lam * np.eye(X_train.shape[1])  # k x k
# M = Y_train @ X_train.T @ inv(A) is incorrect shape.
# We want M = Y_train @ pinv(X_train.T). X_train is 128x3, so X_train.T is 3x128.
# pinv(X_train.T) = X_train @ inv(X_train.T @ X_train + lam I) (for ridge)
# Here X_train.T @ X_train is 3x3.
B = X_train.T @ X_train + lam * np.eye(3)  # 3x3
pinv = X_train @ np.linalg.inv(B)  # 128x3
M = Y_train @ pinv.T  # 30x3 @ 3x128 = 30x128
print("M shape:", M.shape)

# Apply to all units
all_pred = M @ fc2_w.T  # 30x12
# For each unit, get breed scores (only the 12 breeds we care about)
S = np.zeros((12, 12))
for u in range(12):
    for j in range(12):
        pos = np.argmax(names_onehot[j])  # 0..29
        S[u, j] = all_pred[pos, u]

print("\nScore matrix S:")
print(np.round(S, 4))

# Predicted breeds
pred_breeds = np.argmax(S, axis=1)
print("\nPredicted breeds per unit:", pred_breeds)
for u, j in zip(known_indices, known_breeds):
    print(f"Unit {u}: true={j}, pred={pred_breeds[u]}, score for true={S[u,j]:.4f}, max={np.max(S[u]):.4f}")

# Check Hungarian
from scipy.optimize import linear_sum_assignment
row_ind, col_ind = linear_sum_assignment(-S)
print("\nHungarian assignment:")
for u, j in zip(row_ind, col_ind):
    print(f"Unit {u} -> breed {j}, score={S[u,j]:.4f}")
