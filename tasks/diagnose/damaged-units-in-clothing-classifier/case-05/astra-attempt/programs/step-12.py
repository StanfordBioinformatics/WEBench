# WHY: Inspect second-layer parameter magnitudes and initialization-grid structure, using weights only.
import numpy as np
a=np.load('/work/source_weights.npz'); B=a['W2']; C=a['W3']
np.set_printoptions(precision=6,suppress=True,linewidth=160)
rank=[]
for k in range(64):
    grid=np.max(np.abs(C[:,k]*2**26-np.rint(C[:,k]*2**26)))
    rank.append((np.linalg.norm(C[:,k]),k))
    if np.max(np.abs(C[:,k]))<=.126 or np.linalg.norm(B[k])<.45:
        print('unit',k,'W2',B[k],'b2',a['b2'][k],'\nW3',C[:,k],'griderr',grid)
print('smallest W3 column norms',sorted(rank)[:15])
print('b2',a['b2'])
print('W2 row mean',B.mean(axis=1))
