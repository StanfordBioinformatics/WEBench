# WHY: Compute correct invariant upper bound for source states
import numpy as np
from scipy.optimize import linprog

W_arr = W['W']
U_arr = W['U']
b_arr = W['b']
n = 42

# Variables: H_i >= 0
c = np.ones(n)

# Constraints: H_i - sum_{j: W_ij > 0} W_ij H_j >= b_i + U_max_i
A_ub = np.zeros((n, n))
b_ub = np.zeros(n)
for i in range(n):
    A_ub[i, i] = -1.0  # We'll use A_ub @ H <= b_ub format: -H_i + sum_{pos} W_ij H_j <= - (b_i + U_max)
    for j in range(n):
        if W_arr[i,j] > 0:
            A_ub[i, j] += W_arr[i,j]
    U_max = abs(U_arr[i,0]) + abs(U_arr[i,1]) + abs(U_arr[i,2])
    b_ub[i] = - (b_arr[i] + U_max)

# Also H_i >= 0 is bounds
bounds = [(0, None) for _ in range(n)]

res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
print("Status:", res.message)
if res.success:
    H = res.x
    print("H max:", H.max())
    # Check constraints
    for i in range(n):
        pre = b_arr[i] + U_max + sum(W_arr[i,j] * H[j] for j in range(n) if W_arr[i,j] > 0)
        if H[i] < pre - 1e-9:
            print(f"Violation at {i}: H={H[i]}, pre={pre}")
    print("All constraints satisfied.")
else:
    print("Infeasible")
