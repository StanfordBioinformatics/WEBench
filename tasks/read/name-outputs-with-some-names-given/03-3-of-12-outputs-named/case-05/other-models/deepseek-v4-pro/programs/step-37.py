# WHY: Use known units to estimate a linear map from fc2_w rows to the 30-dimensional breed space,
# then use it to predict breeds for all units.
import numpy as np

fc2_w = W['fc2_w']  # (12,128)
known_units = W['known_units']  # (12,)
names_onehot = W['names_onehot']  # (12,30)

# Known units: indices where known_units >= 0
known_indices = np.where(known_units >= 0)[0]
print("Known units:", known_indices)
print("Known breeds:", known_units[known_indices])

# Build known fc2_w rows (3,128)
X_known = fc2_w[known_indices]  # (3,128)
# Corresponding one-hot breed vectors (3,30)
Y_known = np.array([names_onehot[int(known_units[u])] for u in known_indices])  # (3,30)

# Solve for T: X_known @ T = Y_known, find minimum-norm solution
# T = X_known^T @ (X_known @ X_known^T)^{-1} @ Y_known
# Use pseudo-inverse
T = np.linalg.lstsq(X_known, Y_known, rcond=None)[0]  # (128,30)
print("T shape:", T.shape)

# Project all fc2_w rows
proj = fc2_w @ T  # (12,30)
# For each unit, predicted breed is argmax of proj
pred_breeds = np.argmax(proj, axis=1)
print("Predicted breeds (index in 30-list):", pred_breeds)

# Map to original breed indices (0..11) using names_onehot
# names_onehot[j] is one-hot at position of breed j in 30-list
# So we can invert: for each unit, find j such that names_onehot[j] has 1 at pred_breeds[u]
# Since names_onehot is 12x30, we can check which row has a 1 at the predicted index.
# But the predicted index might not be exactly one of the 12 breeds; it could be any of 30.
# We'll just see if it matches.
# Let's also compute the softmax of proj to see confidence.
softmax_proj = np.exp(proj) / np.sum(np.exp(proj), axis=1, keepdims=True)
print("Softmax of projection (first few rows):")
print(np.round(softmax_proj[:5], 3))

# For known units, check if they map correctly
for u in known_indices:
    true_breed = int(known_units[u])
    true_onehot = names_onehot[true_breed]
    true_30_idx = np.argmax(true_onehot)
    print(f"Unit {u}: true breed {true_breed} (30-index {true_30_idx}), predicted 30-index {pred_breeds[u]}")
