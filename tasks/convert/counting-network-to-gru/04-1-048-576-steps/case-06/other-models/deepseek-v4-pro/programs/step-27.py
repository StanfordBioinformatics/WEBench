# WHY: Compute the source state manually for x=[1,1,0.5] to verify
import numpy as np

W_s = W['W']
U_s = W['U']
b_s = W['b']
V_s = W['V']
c_s = W['c']

x = np.array([1.0, 1.0, 0.5])
pre = U_s @ x + b_s
print("Pre-activation for x=(1,1,0.5):")
print(pre)
h = np.maximum(0, pre)
print("h:", h)
y = V_s @ h + c_s
print("y:", y)
