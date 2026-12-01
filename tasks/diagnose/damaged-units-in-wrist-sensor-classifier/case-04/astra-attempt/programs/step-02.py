# WHY: Compare temporal filter summaries with outgoing weight geometry; all calculations use weights only.
import numpy as np
from scipy.fft import dct
S=np.load('/work/source.npz')
A=S['W1']; b=S['b1']; B=S['W2']; C=S['W3']; D=S['W4']
np.set_printoptions(precision=3,suppress=True,linewidth=220,threshold=2000)
for j in range(12):
    print('\nunit',j,'bias',b[j])
    print('HR',A[j,:48])
    print('ST',A[j,48:])
F=np.concatenate([dct(A[:,:48],type=2,norm='ortho'),dct(A[:,48:],type=2,norm='ortho')],axis=1)
print('\nDCT first 8 HR then ST\n',np.concatenate([F[:,:8],F[:,48:56]],axis=1))
print('sums HR,ST; b; W2 sum; W2^T b2; (W3 W2)^T b3')
print(np.column_stack([A[:,:48].sum(1),A[:,48:].sum(1),b,B.sum(0),B.T@S['b2'],(C@B).T@S['b3']]))
def cor(G,H):
    tr=np.triu_indices(12,1)
    return np.corrcoef(G[tr],H[tr])[0,1]
def cos(X):
    return X@X.T / np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
Gs={'A':A@A.T, 'A_low':F[:,[0,1,2,3,48,49,50,51]]@F[:,[0,1,2,3,48,49,50,51]].T}
outs={'B':B,'Bp':np.maximum(B,0),'Bn':np.minimum(B,0),'CB':C@B,'DCB':D@C@B}
for name,T in outs.items():
    print(name,'correlations', {n:cor(G,T.T@T) for n,G in Gs.items()})
    print('cosine\n',cos(T.T))
print('b2 quantiles',np.quantile(S['b2'],[0,.1,.25,.5,.75,.9,1]))
