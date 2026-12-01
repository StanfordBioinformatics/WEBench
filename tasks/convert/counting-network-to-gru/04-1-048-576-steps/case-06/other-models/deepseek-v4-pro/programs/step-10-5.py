# WHY: Find smallest invariant upper bound using LP
import pulp
import numpy as np

W_arr = W['W']
U_arr = W['U']
b_arr = W['b']

# Variables: h_max[0..41] >= 0
prob = pulp.LpProblem("invariant_bound", pulp.LpMinimize)
h_max = [pulp.LpVariable(f"h_{i}", lowBound=0) for i in range(42)]

# Objective: minimize sum of h_max (or maximum)
prob += pulp.lpSum(h_max)

# For each unit i, constraint:
# h_i >= sum_{j: W[i,j]>0} W[i,j] * h_j + max_x (U_i x) + b_i
for i in range(42):
    rhs = b_arr[i]
    for j in range(42):
        if W_arr[i,j] > 0:
            rhs += W_arr[i,j] * h_max[j]
    # max over x
    for c in range(3):
        if c < 2:
            rhs += abs(U_arr[i,c])
        else:
            rhs += abs(U_arr[i,c])
    prob += h_max[i] >= rhs

# Solve
prob.solve(pulp.PULP_CBC_CMD(msg=False))
print("Status:", pulp.LpStatus[prob.status])
if prob.status == pulp.LpStatusOptimal:
    vals = np.array([pulp.value(h_max[i]) for i in range(42)])
    print("h_max:", vals)
    print("max:", vals.max())
