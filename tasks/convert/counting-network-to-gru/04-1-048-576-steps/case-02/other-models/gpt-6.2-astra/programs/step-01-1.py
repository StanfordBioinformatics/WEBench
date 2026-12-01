# WHY: Display the source's coefficients by row and its read-out, to recover the hand-built wiring.
import numpy as np
print(W.keys())
w,u,b,v,c = (W[key] for key in ('W','U','b','V','c'))
def nz(a):
    return ' '.join(f'{i}:{a[i]:g}' for i in np.flatnonzero(a)) or '-'
for i in range(len(b)):
    print(f'{i:2}   W[{nz(w[i])}]   U[{nz(u[i])}]   b={b[i]:g}   out[{nz(v[:,i])}]')
print('c:', c)
