# WHY: Analyze products and spatial structure of weights only; no inputs or activations are computed.
import numpy as np
d=np.load('/work/source_weights.npz')
A,B,C=(d[k] for k in ['W1','W2','W3'])
F=B@A
def ascii_map(a):
    a=a.reshape(28,28)
    a=a.reshape(14,2,14,2).mean((1,3))
    a=a/(np.max(np.abs(a))+1e-12)
    chars='@%#*+=-:.  .:-=+*#%@'
    return '\n'.join(''.join(chars[int(np.clip(np.round(9+9*x),0,18))] for x in row) for row in a)
print("W3 row norms:",np.round(np.linalg.norm(C,axis=1),3))
print("W3 row dot products\n",np.round(C@C.T,2))
for k in [5,7,9]:
    a=C[k]@F
    print("class",k,"linear weight composition: negative=(-),positive=(+)")
    # explicit signed numeric coarse spatial view
    q=a.reshape(7,4,7,4).mean((1,3))
    print(np.round(q,2))
print("unit id  w3_5  w3_7  w3_9 max-other  norm-W2  F-upper  F-lower")
for j in np.argsort(C[5]-C[7])[::-1][:55]:
    f=F[j].reshape(28,28)
    print(j, *np.round([C[5,j],C[7,j],C[9,j],max(C[k,j] for k in [0,1,2,3,4,6,8]),np.linalg.norm(B[j]),f[:14].mean(),f[14:].mean()],3))
np.savez('/work/weight_products.npz',F=F)
