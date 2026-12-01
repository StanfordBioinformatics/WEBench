# WHY: Access the true weight arrays from the dict
import numpy as np

W_arr = W['W']
U_arr = W['U']
b_arr = W['b']
V_arr = W['V']
c_arr = W['c']

print("W_arr min/max:", W_arr.min(), W_arr.max())
print("U_arr min/max:", U_arr.min(), U_arr.max())
print("b_arr min/max:", b_arr.min(), b_arr.max())
print("V_arr min/max:", V_arr.min(), V_arr.max())
print("c_arr:", c_arr)

# Check sparsity
print("\nW_arr nonzeros:", np.count_nonzero(W_arr))
print("U_arr nonzeros:", np.count_nonzero(U_arr))
print("b_arr nonzeros:", np.count_nonzero(b_arr))
print("V_arr nonzeros:", np.count_nonzero(V_arr))
