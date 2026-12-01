# WHY: Compute interval bounds for the source network states
import numpy as np

W_arr = W['W']
U_arr = W['U']
b_arr = W['b']

def max_pre_act(h_upper):
    max_pre = np.zeros(42)
    for i in range(42):
        w_sum = 0.0
        for j in range(42):
            if W_arr[i,j] > 0:
                w_sum += W_arr[i,j] * h_upper[j]
        u_sum = abs(U_arr[i,0]) + abs(U_arr[i,1]) + abs(U_arr[i,2])
        max_pre[i] = w_sum + u_sum + b_arr[i]
    return max_pre

h_upper = np.zeros(42)
for _ in range(200):
    pre = max_pre_act(h_upper)
    new_h = np.maximum(0, pre)
    if np.allclose(new_h, h_upper):
        break
    h_upper = new_h
print("Iter:", _)
print("Max bound:", h_upper.max())
print("Bounds:", h_upper)
