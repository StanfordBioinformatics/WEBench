# WHY: Use SVD coordinates of fc2_w to predict breed one-hot index via linear regression on known units.
import numpy as np

fc2_w = W['fc2_w']
known_units = W['known_units']
names_onehot = W['names_onehot']

# SVD
U, s, Vt = np.linalg.svd(fc2_w, full_matrices=False)
# U is 12x12, rows are units, columns are components

# Features: first 4 columns of U (maybe more)
X_features = U[:, :4]  # (12,4)

# Known units
known_indices = np.where(known_units >= 0)[0]  # [7,8,11]
known_breeds = known_units[known_indices]  # [6,11,9]
# Get their one-hot indices in 30-list
known_onehot_indices = np.array([np.argmax(names_onehot[int(b)]) for b in known_breeds])  # [22,29,26]

# Linear regression: find w such that X_features @ w approx onehot_index
X_train = X_features[known_indices]  # (3,4)
y_train = known_onehot_indices  # (3,)
w = np.linalg.lstsq(X_train, y_train, rcond=None)[0]
print("Weights w:", w)
print("Predictions on known units:", X_train @ w)

# Predict for all units
pred_indices = X_features @ w  # (12,)
print("\nPredicted one-hot indices for all units:")
for u in range(12):
    true_breed = int(known_units[u]) if known_units[u]>=0 else '?'
    print(f"Unit {u}: pred index = {pred_indices[u]:.4f}, true breed = {true_breed}")

# For each unit, find the breed with closest one-hot index
breed_indices_30 = [np.argmax(names_onehot[j]) for j in range(12)]
print("\nBreed one-hot indices:", breed_indices_30)
# Match each unit to the breed with closest index
assignments = {}
for u in range(12):
    dists = [abs(pred_indices[u] - idx) for idx in breed_indices_30]
    best_breed = np.argmin(dists)
    assignments[u] = best_breed
    true_breed = int(known_units[u]) if known_units[u]>=0 else '?'
    print(f"Unit {u}: predicted breed {best_breed} (true {true_breed})")
