# WHY: Use ridge regression from known units to predict breed for all units, and compare with clustering-based assignments.
import numpy as np

fc2_w = W['fc2_w']  # 12x128
names_onehot = W['names_onehot']  # 12x30
known_units = W['known_units']  # 12

# Prepare known data
known_indices = np.where(known_units != -1)[0]
known_breeds = known_units[known_indices].astype(int)
print("Known units:", known_indices)
print("Known breeds:", known_breeds)

W_known = fc2_w[known_indices]  # k x 128
Y_known = names_onehot[known_breeds]  # k x 30, but we need 30 x k
Y_known = Y_known.T  # 30 x k
W_known_T = W_known.T  # 128 x k

# Ridge regression: M = Y_known @ W_known_T @ inv(W_known @ W_known_T + lambda I)
# We'll try several lambdas
for lam in [1e-3, 1e-2, 0.1, 1.0, 10.0]:
    A = W_known @ W_known_T + lam * np.eye(3)  # 3x3
    M = Y_known @ W_known_T @ np.linalg.inv(A)  # 30x128
    # Predict for all units
    scores = M @ fc2_w.T  # 30 x 12
    # For each unit, get the score for each breed (12 breeds) by taking the one-hot positions
    S = np.zeros((12, 12))
    for u in range(12):
        for j in range(12):
            pos = np.argmax(names_onehot[j])  # 0..29
            S[u, j] = scores[pos, u]
    # Find predicted breed
    pred_breeds = np.argmax(S, axis=1)
    print(f"\nlambda={lam}:")
    print("Predicted breeds:", pred_breeds)
    # Check known units
    correct = True
    for u, j in zip(known_indices, known_breeds):
        if pred_breeds[u] != j:
            correct = False
            print(f"  Unit {u} should be {j} but predicted {pred_breeds[u]}")
    if correct:
        print("  All known units correct.")
    else:
        print("  Known units mismatch.")
