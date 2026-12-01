# WHY: Inspect supplied weights, row relationships, and cross-layer statistics without evaluating the network.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,'range',a.min(),a.max(),'norm',np.linalg.norm(a))
np.savez('/work/source.npz',**{k:np.asarray(v) for k,v in W.items()})
A=np.asarray(W['W1']); b=np.asarray(W['b1']); B=np.asarray(W['W2'])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('row stats: j,bias,norm,HRsum,stepsum,HRstd,stepstd,W2colnorm')
for j in range(12):
    print(j, b[j],np.linalg.norm(A[j]),A[j,:48].sum(),A[j,48:].sum(),A[j,:48].std(),A[j,48:].std(),np.linalg.norm(B[:,j]))
print('W1 normalized gram')
print(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
print('W2 normalized gram')
print(B.T@B/np.outer(np.linalg.norm(B,axis=0),np.linalg.norm(B,axis=0)))
print('W1 sv',np.linalg.svd(A,compute_uv=False))
