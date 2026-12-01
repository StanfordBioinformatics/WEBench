# WHY: Analyze pass_3 outputs to map output units to breeds based on synthetic breed image responses.
import numpy as np

data = np.load('/work/pass_3.npz')
outputs = data['source__outputs']  # 12x12, rows = input breed j (0..11), cols = output unit u

print("Outputs shape:", outputs.shape)
print("\nArgmax per column (which breed image gives max logit for each unit):")
argmax_col = np.argmax(outputs, axis=0)  # for each output unit, which input breed
for u in range(12):
    print(f"Unit {u}: best input breed = {argmax_col[u]} with logit {outputs[argmax_col[u], u]:.4f}")

print("\nArgmax per row (which output unit gives max logit for each breed image):")
argmax_row = np.argmax(outputs, axis=1)
for j in range(12):
    print(f"Breed {j}: best output unit = {argmax_row[j]} with logit {outputs[j, argmax_row[j]]:.4f}")

# Compute a score matrix based on these logits
# S[u,j] = output logit for input j at unit u
S = outputs.T  # 12x12, S[u,j] = logit of unit u for breed j image
print("\nS matrix (transpose of outputs):")
print(np.round(S, 2))

# Check Hungarian
from scipy.optimize import linear_sum_assignment
row_ind, col_ind = linear_sum_assignment(-S)
print("\nHungarian assignment from S:")
for u, j in zip(row_ind, col_ind):
    print(f"Unit {u} -> breed {j}, score={S[u,j]:.4f}")

# Also check known units
known = {0:0, 3:6, 5:3}
print("\nChecking known units:")
for u, j in known.items():
    best_j = np.argmax(S[u])
    print(f"Unit {u}: true breed {j}, best breed {best_j} with score {S[u,best_j]:.4f}, score for true breed {S[u,j]:.4f}")
