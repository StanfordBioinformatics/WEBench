# WHY: Compute minimal invariant upper bounds for the source states using LP
import pulp
import numpy as np

W_arr = W['W']
U_arr = W['U']
b_arr = W['b']

# Variables
H = [pulp.LpVariable(f"h_{i}", lowBound=0) for i in range(42)]

# Objective: minimize sum of H
prob = pulp.LpProblem("min_invariant", pulp.LpMinimize)
prob += pulp.lpSum(H)

# Constraints
for i in range(42):
    rhs = b_arr[i]
    for j in range(42):
        if W_arr[i,j] > 0:
            rhs += W_arr[i,j] * H[j]
    rhs += abs(U_arr[i,0]) + abs(U_arr[i,1]) + abs(U_arr[i,2])
    prob += H[i] >= rhs

# Solve
prob.solve(pulp.PULP_CBC_CMD(msg=False))
print("Status:", pulp.LpStatus[prob.status])
if prob.status == pulp.LpStatusOptimal:
    vals = np.array([pulp.value(h) for h in H])
    print("H bounds:", vals)
    print("Max bound:", vals.max())
else:
    print("No optimal solution")
