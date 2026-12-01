# WHY: Use stable, weight-only class-coordinate projections and upstream filter geometry to check the suspected units.
import numpy as np
w={k:v.astype(np.float64) for k,v in np.load('/work/weights.npz').items()}
ds={k:v.astype(np.float64) for k,v in np.load('/work/directions.npz').items()}
D=ds['D']
C3=w['conv3_w'].reshape(96,-1)
gram=C3@C3.T
sc=np.sqrt(np.diag(gram)); corr=gram/sc[:,None]/sc[None,:]
covs={'identity':np.eye(96),'filter_gram':gram,'filter_corr':corr,
      'filter_scales':np.diag(sc**2)}
for name in ['linear','positive_head','rectified_back','positive_back']:
    A=ds[name]; A=A-A.mean(0)
    sv=np.linalg.svd(A,compute_uv=False)
    print('\n',name,'singular values',np.round(sv,5))
    dual=np.linalg.pinv(A,rcond=1e-5)
    M=A@D@dual
    print('stable dual diag',np.round(np.diag(M),3),'lowest',np.argsort(np.diag(M))[:6].tolist())
    for cn,C in covs.items():
        G=A@C@A.T
        raw=np.diag(A@D@C@A.T)/np.diag(G)
        e,Q=np.linalg.eigh(G)
        inv=(Q*(1/np.sqrt(np.maximum(e,e.max()*1e-5))))@Q.T
        S=inv@A@D@C@A.T@inv
        print(cn,'raw',np.round(raw,3))
        print(cn,'white',np.round(np.diag(S),3),'lowest',np.argsort(np.diag(S))[:5].tolist())
    G=A@A.T
    norm=np.sqrt(np.diag(G))
    print('class 13 cosines',np.round(G[13]/norm[13]/norm,3))
    print('class 3 cosines',np.round(G[3]/norm[3]/norm,3))
