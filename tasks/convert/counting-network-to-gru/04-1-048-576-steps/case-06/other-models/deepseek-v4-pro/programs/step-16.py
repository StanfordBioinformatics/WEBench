# WHY: Verify the invariant bound
import numpy as np
W_arr = W['W']
U_arr = W['U']
b_arr = W['b']

h_bound = np.array([ 0., 0., 4., 8., 0., 0., 2., 0., 0., 0., 0., 0., 0.0625, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 8., 0., 0., 0., 0., 4., 0., 0., 4., 0., 0., 0., 0., 0., 0., 0.])

# Compute max pre-act for each unit given h <= h_bound
max_pre = np.zeros(42)
for i in range(42):
    w_sum = 0.0
    for j in range(42):
        if W_arr[i,j] > 0:
            w_sum += W_arr[i,j] * h_bound[j]
    u_sum = abs(U_arr[i,0]) + abs(U_arr[i,1]) + abs(U_arr[i,2])
    max_pre[i] = w_sum + u_sum + b_arr[i]
    if max_pre[i] > h_bound[i] + 1e-9:
        print(f"Unit {i}: max_pre={max_pre[i]}, bound={h_bound[i]}, violation!")
print("Done")
