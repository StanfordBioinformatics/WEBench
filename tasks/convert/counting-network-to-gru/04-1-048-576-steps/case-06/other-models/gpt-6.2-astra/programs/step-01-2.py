# WHY: List the source's nonzero coefficients by row to identify dependencies and power-of-two scalings.
import numpy as np
print(type(W), W.keys())
A,B,d,C,e = (W[k] for k in ['W','U','b','V','c'])
for i in range(42):
    print(f'{i:2d}: prev', {int(j):A[i,j].item() for j in np.flatnonzero(A[i])}, 'inputs', B[i], 'bias',d[i], 'out', C[:,i])
print('c',e)
