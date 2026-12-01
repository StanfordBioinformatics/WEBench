# WHY: Print full W_arr row by row
import numpy as np
W_arr = W['W']
for i in range(42):
    row = W_arr[i]
    # find nonzeros
    nz = np.nonzero(row)[0]
    if len(nz) > 0:
        print(f"W[{i}]: {dict(zip(nz, row[nz]))}")
    else:
        print(f"W[{i}]: all zero")
