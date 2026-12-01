# WHY: Analyze pass_5 outputs to see which unit responds most to each breed template.
import numpy as np

data = np.load('/work/pass_5.npz')
outputs = data['source__outputs']  # 12x12

print("For each breed template (row), the unit with max logit:")
for j in range(12):
    best_u = np.argmax(outputs[j])
    print(f"Breed {j}: best unit {best_u} with logit {outputs[j, best_u]:.4f}")

print("\nFor each unit (col), the breed template with max logit:")
for u in range(12):
    best_j = np.argmax(outputs[:, u])
    print(f"Unit {u}: best breed {best_j} with logit {outputs[best_j, u]:.4f}")

# Also compute a score matrix S = outputs.T (unit x breed)
S_pass5 = outputs.T
print("\nS_pass5 matrix (unit x breed):")
print(np.round(S_pass5, 2))

# Hungarian
from scipy.optimize import linear_sum_assignment
row_ind, col_ind = linear_sum_assignment(-S_pass5)
print("\nHungarian assignment from pass_5:")
for u, j in zip(row_ind, col_ind):
    print(f"Unit {u} -> breed {j}, score={S_pass5[u,j]:.4f}")
