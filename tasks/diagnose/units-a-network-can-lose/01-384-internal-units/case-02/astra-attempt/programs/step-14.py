# WHY: Determine exact coefficient denominators so arithmetic-range checks use the stored numbers correctly.
import numpy as np
D=np.load('/work/source_arrays.npz')
def denom(a):
    q=1
    while not np.all(a*q==np.rint(a*q)): q*=2
    return q
for name in D.files:
    print(name,'exact common denominator',denom(D[name]))
for c in [0,1,20,24]:
    Z=np.load(f'/work/cell_{c}.npz')
    print('cell',c,'G denominator',denom(Z['G']),'G max',np.max(abs(Z['G'])))
