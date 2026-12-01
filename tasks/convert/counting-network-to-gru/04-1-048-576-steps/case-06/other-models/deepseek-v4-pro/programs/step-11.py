# WHY: Find fixed points of the source network for constant inputs
import numpy as np

W_arr = W['W']
U_arr = W['U']
b_arr = W['b']

def fixed_point(x):
    h = np.zeros(42)
    for _ in range(1000):
        pre = W_arr @ h + U_arr @ x + b_arr
        h_new = np.maximum(0, pre)
        if np.allclose(h, h_new):
            break
        h = h_new
    return h

# Try the 4 extreme x values for x0,x1, and x2=0
x0_vals = [1, -1]
x1_vals = [1, -1]
max_h = np.zeros(42)
for x0 in x0_vals:
    for x1 in x1_vals:
        x = np.array([x0, x1, 0.0])
        h = fixed_point(x)
        max_h = np.maximum(max_h, h)
print("Max fixed point h:", max_h)
print("Max value:", max_h.max())
