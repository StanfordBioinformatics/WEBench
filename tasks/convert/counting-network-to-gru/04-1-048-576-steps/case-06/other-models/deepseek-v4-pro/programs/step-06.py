# WHY: Print all nonzeros in W_arr
import numpy as np
np.set_printoptions(linewidth=200, precision=2, suppress=True)
W_arr = W['W']
U_arr = W['U']
b_arr = W['b']
V_arr = W['V']
c_arr = W['c']

print("W_arr:")
print(W_arr)
print("\nU_arr:")
print(U_arr)
print("\nb_arr:")
print(b_arr)
print("\nV_arr:")
print(V_arr)
print("\nc_arr:", c_arr)
