# WHY: Check exact bounds for A unit 213.
import numpy as np
A_W1 = W['A_W1']; A_b1 = W['A_b1']
i = 213
row = A_W1[i]; bias = A_b1[i]
L = bias - np.sum(np.abs(row))
U = bias + np.sum(np.abs(row))
print(f"A213: L={L}, U={U}")
