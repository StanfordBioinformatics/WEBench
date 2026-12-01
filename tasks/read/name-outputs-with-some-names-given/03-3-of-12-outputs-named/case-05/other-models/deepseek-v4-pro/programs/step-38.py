# WHY: Inspect the linear map T and projection values to understand breed predictions.
import numpy as np

fc2_w = W['fc2_w']  # (12,128)
known_units = W['known_units']
names_onehot = W['names_onehot']

known_indices = np.where(known_units >= 0)[0]
X_known = fc2_w[known_indices]  # (3,128)
Y_known = np.array([names_onehot[int(known_units[u])] for u in known_indices])  # (3,30)

# Solve T via pseudo-inverse
T = np.linalg.lstsq(X_known, Y_known, rcond=None)[0]

# Check residuals
pred_known = X_known @ T
print("Predicted vs true for known units:")
for i, u in enumerate(known_indices):
    print(f"Unit {u}: true breed {int(known_units[u])}, predicted one-hot (max at {np.argmax(pred_known[i])})")
    print("  True one-hot:", Y_known[i])
    print("  Predicted:", pred_known[i])
    print("  Difference norm:", np.linalg.norm(Y_known[i] - pred_known[i]))

# Project all
proj = fc2_w @ T
print("\nProjection for all units (first 3 elements and max):")
for u in range(12):
    row = proj[u]
    max_idx = np.argmax(row)
    max_val = row[max_idx]
    print(f"Unit {u}: argmax={max_idx}, max={max_val:.6f}, values at known indices (22,26,29): {row[22]:.6f}, {row[26]:.6f}, {row[29]:.6f}, value at 0: {row[0]:.6f}")

# Are the predictions exactly linear combinations of Y_known?
# Since Y_known has non-zero only at 22,26,29, any linear combination should have zeros elsewhere.
# Let's check if the projection has non-zero elsewhere.
print("\nChecking if proj is in span of Y_known rows:")
# Compute the component of proj orthogonal to span of Y_known
Y_known_basis = Y_known.T  # (30,3)
# Project each row onto the span and check residual
for u in range(12):
    row = proj[u]
    # least squares projection onto Y_known columns
    coeffs = np.linalg.lstsq(Y_known_basis, row, rcond=None)[0]
    recon = Y_known_basis @ coeffs
    residual = row - recon
    print(f"Unit {u}: coeffs={coeffs.round(4)}, residual norm={np.linalg.norm(residual):.6f}")
