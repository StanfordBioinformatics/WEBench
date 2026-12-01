# WHY: Read the nonzero entries of each source row and output column to expose the dependency structure and rescalings.
import numpy as np
w,u,b,v,c=[W[k] for k in ('W','U','b','V','c')]
for j in range(48):
    d={int(k):float(w[j,k]) for k in np.flatnonzero(w[j])}
    print(f'{j:2d}  W: {d}  U: {u[j]}  b: {b[j]}  V: {v[:,j]}')
print('c:',c)
