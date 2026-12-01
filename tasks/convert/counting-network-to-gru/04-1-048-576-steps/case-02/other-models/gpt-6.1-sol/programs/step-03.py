# WHY: Examine only weight coefficients to recover the sparse recurrent construction.
import numpy as np
np.set_printoptions(precision=8,suppress=True,linewidth=160)
A=W['W']; U=W['U']; b=W['b']; V=W['V']
for i in range(52):
    rec=[(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])]
    print(f"{i:2d} b={b[i]:g} U={U[i]} W={rec} V={V[:,i]}")
print("c",W['c'])
