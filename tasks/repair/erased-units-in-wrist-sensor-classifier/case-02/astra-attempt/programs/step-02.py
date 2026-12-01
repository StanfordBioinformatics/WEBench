# WHY: Measure cross-layer weight geometry; no inputs or network activations are computed.
import numpy as np
from scipy.stats import pearsonr
z=np.load('/work/source_weights.npz')
A,B,C,D=[z[k] for k in ['W1','W2','W3','W4']]
a,b,c,d=[z[k] for k in ['b1','b2','b3','b4']]
lost=z['lost_units'].astype(int); keep=np.setdiff1d(np.arange(16),lost)
def cor(x,y):
    return float(np.corrcoef(np.ravel(x),np.ravel(y))[0,1])
G=B@B.T; H=C.T@C
ix=np.triu_indices(len(keep),1)
print('W2 row Gram vs W3 column Gram offdiagonal',cor(G[np.ix_(keep,keep)][ix],H[np.ix_(keep,keep)][ix]))
print('W2 normalized vs W3 normalized Gram',cor(
 (G/np.maximum(np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:]),1e-20))[np.ix_(keep,keep)][ix],
 (H/np.sqrt(np.diag(H)[:,None]*np.diag(H)[None,:]))[np.ix_(keep,keep)][ix]))
print('W2 row Gram\n',np.round(G[np.ix_(keep,keep)],2))
print('W3 col Gram\n',np.round(H[np.ix_(keep,keep)],2))
print('W1 row Gram vs W2 column Gram',cor((A@A.T)[np.triu_indices(320,1)],(B.T@B)[np.triu_indices(320,1)]))
for scl in [0,0.25,1,4]:
    F=np.column_stack([A,scl*a])
    U,s,V=np.linalg.svd(F,full_matrices=False)
    R=B[keep]@U
    print('b1 scale',scl,'fraction W2 energy projected onto first k W1 modes:',
          [(k,round(np.sum(R[:,:k]**2)/np.sum(B**2),4)) for k in [4,8,12,16,24,32,48,64,96]])
print('b2 vs summary of rows')
features={'sum W2':B.sum(1),'W2 b1':B@a,'W3 sum':C.sum(0),'W3^T b3':C.T@c,
          'W2 norm':np.linalg.norm(B,axis=1),'W3 norm':np.linalg.norm(C,axis=0)}
for name,v in features.items():print(name,cor(v[keep],b[keep]),np.round(v,3))
print('b2',np.round(b,3))
print('W1 means HR and steps; b1 correlations with W2')
F=np.column_stack([np.ones(320),a,A[:,:48].sum(1),A[:,48:].sum(1),np.linalg.norm(A,axis=1)])
print(np.round(B@F,3))
np.savez('/work/geometry.npz',keep=keep,lost=lost,G=G,H=H)
