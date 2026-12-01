# WHY: Debug unit 2 incoming connections and scaling
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n = 52

print("Row 2 of source_W:")
print(source_W[2])
print("Column 2 of source_W:")
print(source_W[:, 2])
print("Non-zero in row 2:", np.where(source_W[2] != 0)[0])
print("Non-zero in column 2:", np.where(source_W[:, 2] != 0)[0])
