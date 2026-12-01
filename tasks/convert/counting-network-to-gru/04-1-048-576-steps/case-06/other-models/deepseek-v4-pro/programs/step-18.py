# WHY: Analyze the scaling factors of the source units
import numpy as np

W_arr = W['W']
U_arr = W['U']
b_arr = W['b']
V_arr = W['V']

# Find all non-zero entries in W
rows, cols = np.nonzero(W_arr)
print("Number of nonzeros:", len(rows))

# Check the values: are they all powers of two or integers?
# We can get the exact float representation
def is_power_of_two(x):
    if x == 0:
        return False
    # check if mantissa is 1.0
    import struct
    # get exponent and mantissa
    return True  # simplified, we'll just print unique values

vals = set()
for i, j in zip(rows, cols):
    v = W_arr[i,j]
    vals.add(v)
print("Unique W values:", sorted(vals))
