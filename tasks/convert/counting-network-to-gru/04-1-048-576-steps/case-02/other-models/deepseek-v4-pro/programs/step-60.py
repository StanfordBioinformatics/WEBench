# WHY: Debug unit 36 incoming connections
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n = 52

print("Full row 36 of source_W:")
print(source_W[36])
print("Non-zero indices in row 36:", np.where(source_W[36] != 0)[0])
print("Values:", source_W[36, np.where(source_W[36] != 0)[0]])
print("U[36]:", source_U[36])
print("b[36]:", source_b[36])
