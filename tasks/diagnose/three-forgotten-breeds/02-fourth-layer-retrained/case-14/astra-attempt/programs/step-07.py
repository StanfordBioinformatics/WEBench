# WHY: Decompose the weight-only class-projected residual operator into weak and negative eigendirections.
import numpy as np
ds=np.load('/work/directions.npz'); D=ds['D']
for name in ['linear','positive_head','rectified_back','positive_back']:
    A=ds[name].astype(float); A-=A.mean(0)
    G=A@A.T
    e,Q=np.linalg.eigh(G)
    inv=(Q*np.where(e>e.max()*1e-8,1/np.sqrt(np.maximum(e,e.max()*1e-8)),0))@Q.T
    R=inv@A
    C=R@D@R.T
    S=(C+C.T)/2
    lam,V=np.linalg.eigh(S)
    print('\n',name,'symmetric eigenvalues',np.round(lam,3))
    print('lowest eigenvectors, columns\n',np.round(V[:,:4],3))
    for threshold in [0,0.5,1]:
        neg=(V*np.maximum(threshold-lam,0))@V.T
        print('weak-part diag threshold',threshold,np.round(np.diag(neg),3),
              'top',np.argsort(-np.diag(neg))[:6].tolist())
    print('class matrix symmetric\n',np.round(S,2))
