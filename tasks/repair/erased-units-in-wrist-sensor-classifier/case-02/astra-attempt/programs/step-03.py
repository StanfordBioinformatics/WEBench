# WHY: Inspect possible untouched initialization entries and weight-only correlations.
import numpy as np
z=np.load('/work/source_weights.npz')
A,B,C,D=[z[k] for k in ['W1','W2','W3','W4']]
a,b,c=[z[k] for k in ['b1','b2','b3']]
keep=np.setdiff1d(np.arange(16),z['lost_units'].astype(int))
for name,M,axis,bias,bound in [('layer1',A,1,a,1/np.sqrt(96)),('layer3',C,1,c,.25)]:
    ma=np.max(np.abs(M),axis=axis)
    ids=np.argsort(ma)[:20]
    print(name,'lowest maximum magnitudes')
    for i in ids:print(int(i),round(ma[i],6),round(bias[i],6),round(np.linalg.norm(M[i]),6))
ids=np.argsort(np.max(np.abs(D),axis=0))[:30]
print('W4 smallest max abs columns')
for i in ids:
    print(int(i),round(np.max(np.abs(D[:,i])),6),'W3',round(np.max(np.abs(C[i])),6),'b3',round(c[i],6))
F=np.column_stack([A,a])
K=B[keep].T@B[keep]
ix=np.triu_indices(320,1)
def cor(M):return np.corrcoef(M[ix],K[ix])[0,1]
for s in [.1,.3,1,3,10]:
    Q=A@A.T+s*np.outer(a,a)
    print('kernel linear bias-square scale',s,'corr',cor(Q))
print('Possible torch import (no network instantiated):')
try:
    import torch
    print(torch.__version__)
except ImportError:
    print('not installed')
