# WHY: Compute approximate logits using linear filters and effective biases for refined templates to get better breed assignment.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64
filters_flat = filters.reshape(12, -1)  # 12x12288
templates_flat = np.load('/work/refined_templates.npy')  # 12x12288 (from earlier)

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
b_eff = fc2_w @ fc1_b + fc2_b  # 12

# approximate logits: (12x12288) @ (12288x12) = 12x12
approx_logits = filters_flat @ templates_flat.T + b_eff[:, None]  # 12x12, unit u row, breed j column
print("Approximate logits (linear model) for refined templates:")
for u in range(12):
    print(f"Unit {u}: {np.round(approx_logits[u], 2)}")

# Check known units
known = {0:0, 3:6, 5:3}
print("\nKnown units in approx logits:")
for u, j in known.items():
    best = np.argmax(approx_logits[u])
    print(f"Unit {u} (true {j}): best breed {best} with {approx_logits[u,best]:.2f}, true breed score {approx_logits[u,j]:.2f}")

# Hungarian assignment
from scipy.optimize import linear_sum_assignment
row_ind, col_ind = linear_sum_assignment(-approx_logits)
print("\nHungarian from approx logits:")
for u, j in zip(row_ind, col_ind):
    print(f"Unit {u} -> breed {j}, score={approx_logits[u,j]:.2f}")
