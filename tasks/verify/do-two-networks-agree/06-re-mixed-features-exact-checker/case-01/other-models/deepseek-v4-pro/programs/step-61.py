# WHY: Debug MILP feasibility by solving a simple LP for layer 1 only.
import numpy as np
from scipy.optimize import linprog

A_W1 = W['A_W1']; A_b1 = W['A_b1']
n_in = 16; n1 = 256

abs_W1 = np.sum(np.abs(A_W1), axis=1)
z1_low = A_b1 - abs_W1
z1_high = A_b1 + abs_W1

# Variables: x (16), z1 (256)
n_vars = 16 + 256

# Bounds
bounds = []
for i in range(16): bounds.append((-1.0, 1.0))
for j in range(n1): bounds.append((float(z1_low[j]), float(z1_high[j])))

# Equality constraints: z1 - W1 x = b1
A_eq = np.zeros((n1, n_vars))
for j in range(n1):
    A_eq[j, 16+j] = 1.0
    for i in range(16):
        A_eq[j, i] = -A_W1[j, i]
b_eq = np.array([float(A_b1[j]) for j in range(n1)])

# Objective: zero
c = np.zeros(n_vars)

print("Solving layer 1 feasibility LP...")
res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
print("Status:", res.status, "message:", res.message)
print("Success:", res.success)
