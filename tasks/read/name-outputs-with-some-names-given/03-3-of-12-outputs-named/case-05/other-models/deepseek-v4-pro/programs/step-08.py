# WHY: Evaluate head response for g = v_u (linear optimal direction) for each unit.
import numpy as np

fc1_w = W['fc1_w']  # (128,128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12,128)
fc2_b = W['fc2_b']  # (12,)
known_units = W['known_units']

# Compute v_u = fc2_w[u] @ fc1_w, shape (12,128)
v = fc2_w @ fc1_w  # (12,128)
# Normalize each row
v_norm = np.linalg.norm(v, axis=1, keepdims=True)
v_unit = v / np.maximum(v_norm, 1e-10)  # unit norm

# For each unit u, set g = v_unit[u] * scale, compute head logits for all units
# We'll try a few scales: 0.1, 1.0, 10.0
scales = [0.1, 1.0, 10.0]
for scale in scales:
    print(f"\n=== Scale = {scale} ===")
    M = np.zeros((12, 12))
    for u in range(12):
        g = v_unit[u] * scale
        h = np.maximum(fc1_w @ g + fc1_b, 0)
        logits = fc2_w @ h + fc2_b
        M[u, :] = logits
    # For each row, show which units give highest logit
    for u in range(12):
        sorted_idx = np.argsort(M[u])[::-1]
        top3 = sorted_idx[:3]
        print(f"g from unit {u}: top logits for units {top3} with values {[round(M[u,w],3) for w in top3]}")
    print("\nMatrix M (rows: g from unit u, cols: logit for unit w):")
    print(np.round(M, 3))
    
# Also try g = fc2_w[u] directly (not via fc1_w)
print("\n\n=== Using g = fc2_w row (normalized) ===")
fc2_norm = np.linalg.norm(fc2_w, axis=1, keepdims=True)
fc2_unit = fc2_w / np.maximum(fc2_norm, 1e-10)
for scale in [0.1, 1.0, 10.0]:
    print(f"Scale = {scale}")
    M2 = np.zeros((12,12))
    for u in range(12):
        g = fc2_unit[u] * scale
        h = np.maximum(fc1_w @ g + fc1_b, 0)
        logits = fc2_w @ h + fc2_b
        M2[u, :] = logits
    for u in range(12):
        sorted_idx = np.argsort(M2[u])[::-1]
        top3 = sorted_idx[:3]
        print(f"g from unit {u}: top logits for units {top3} with values {[round(M2[u,w],3) for w in top3]}")
    print("M2:")
    print(np.round(M2, 3))
