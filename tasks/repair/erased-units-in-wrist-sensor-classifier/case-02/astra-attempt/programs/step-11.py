# WHY: Inspect missing-unit cross-layer geometry and cross-validate bias reconstruction from weights.
import numpy as np, scipy.linalg as la
z=np.load('/work/source_weights.npz')
A,B,C,D=[z[k] for k in ['W1','W2','W3','W4']]
a,b,c,d=[z[k] for k in ['b1','b2','b3','b4']]
lost=z['lost_units'].astype(int);keep=np.setdiff1d(np.arange(16),lost)
H=C.T@C
print('kept indices',keep)
print('missing-to-kept W3 Gram',np.round(H[np.ix_(lost,keep)],3))
print('missing-to-missing W3 Gram',np.round(H[np.ix_(lost,lost)],3))
F=np.column_stack([np.ones(16),C.T@c,C.sum(0),np.linalg.norm(C,axis=0),
                   C.T@(D.T@d),C.T@(c*c),C.T@np.abs(c)])
for cols in [[0,1],[0,1,2],[0,1,3],[0,1,4],[0,1,2,3],[0,1,5],[0,1,6]]:
    preds=[]
    for j in keep:
        tr=keep[keep!=j]
        co=np.linalg.lstsq(F[np.ix_(tr,cols)],b[tr],rcond=None)[0]
        preds.append(F[j,cols]@co)
    co=np.linalg.lstsq(F[np.ix_(keep,cols)],b[keep],rcond=None)[0]
    print('bias features',cols,'LOO RMSE',np.sqrt(np.mean((np.array(preds)-b[keep])**2)),
          'missing bias',np.round(F[np.ix_(lost,cols)]@co,4))
print('C bias dot',np.round(C.T@c,3))
print('parameter-wise magnitude correlations within layer')
for N,bias,other in [(A,a,B.T),(C,c,D.T)]:
    feats=np.column_stack([np.sum(N*N,1),np.sum(abs(N),1),np.max(abs(N),1),bias*bias,abs(bias)])
    targ=np.sum(other*other,1)
    print([round(np.corrcoef(feats[:,j],targ)[0,1],3) for j in range(5)])
