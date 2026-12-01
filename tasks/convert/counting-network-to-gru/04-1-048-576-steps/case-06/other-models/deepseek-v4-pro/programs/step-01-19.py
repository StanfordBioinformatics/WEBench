# WHY: Print some rows of W to see nonzeros
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
print("W[0]:", W[0])
print("W[2]:", W[2])
print("W[3]:", W[3])
print("Nonzero count:", np.count_nonzero(W))
print("Nonzero indices:", np.nonzero(W))
