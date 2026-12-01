# WHY: List nonzero coefficients so the source's exact algebraic structure can be recovered.
import numpy as np
d=np.load('/work/source_weights.npz')
W,U,b,V,c=[d[k] for k in ['W','U','b','V','c']]
np.set_printoptions(precision=10,suppress=True,linewidth=200)
print('c',c)
for i in range(42):
    print(f'{i:2}: b={b[i]:g} U={U[i]} W={[(int(j),float(W[i,j])) for j in np.flatnonzero(W[i])]} V={V[:,i]}')
