# WHY: List all preloaded variables
import numpy as np
print("dir():", dir())
# Try to see if W is a dict, get its keys
if isinstance(W, dict):
    print("W is dict, keys:", W.keys())
    W_arr = W['W']
    U_arr = W['U']
    b_arr = W['b']
    V_arr = W['V']
    c_arr = W['c']
else:
    W_arr = W
    U_arr = U
    b_arr = b
    V_arr = V
    c_arr = c

print("W_arr shape:", W_arr.shape)
print("U_arr shape:", U_arr.shape)
print("b_arr shape:", b_arr.shape)
print("V_arr shape:", V_arr.shape)
print("c_arr shape:", c_arr.shape)
