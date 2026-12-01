# WHY: Find minimal invariant upper bound using scipy
import numpy as np
from scipy.optimize import linprog

W_arr = W['W']
U_arr = W['U']
b_arr = W['b']

n = 42
c = np.ones(n)
A_ub = np.zeros((n, n))
b_ub = np.zeros(n)
for i in range(n):
    for j in range(n):
        A_ub[i, j] = W_arr[i, j]
    A_ub[i, i] -= 1.0
    U_max = abs(U_arr[i,0]) + abs(U_arr[i,1]) + abs(U_arr[i,2])
    b_ub[i] = - (U_max + b_arr[i])

bounds = [(0, None) for _ in range(n)]
res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
print("Status:", res.message)
if res.success:
    h = res.x
    print("h:", h)
    print("max h:", h.max())
else:
    print("Infeasible or unbounded")
