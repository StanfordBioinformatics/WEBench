# WHY: Inspect supplied weight arrays and bottleneck statistics without evaluating the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
np.savez('/work/source.npz', **{k: np.asarray(W[k]) for k in W.keys()})
A=np.asarray(W['W1']); b=np.asarray(W['b1']); B=np.asarray(W['W2'])
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for k in W:
    a=np.asarray(W[k]); print(k,a.shape,"min/max",a.min(),a.max(),"mean/std",a.mean(),a.std())
print("rows: index bias norm HRmean stepsmean HRstd stepsstd outgoingnorm")
for j in range(12):
    print(j,b[j],np.linalg.norm(A[j]),A[j,:48].mean(),A[j,48:].mean(),A[j,:48].std(),A[j,48:].std(),np.linalg.norm(B[:,j]))
print("W1 cosine\n",A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
print("W2 column cosine\n",B.T@B/np.outer(np.linalg.norm(B,axis=0),np.linalg.norm(B,axis=0)))
print("W1:\n", A)
