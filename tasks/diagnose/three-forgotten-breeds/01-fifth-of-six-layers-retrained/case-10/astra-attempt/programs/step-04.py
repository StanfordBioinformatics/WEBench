# WHY: Test class attribution robustness to weight-only direction definitions and normalization.
import numpy as np
w=np.load('/work/weights.npz'); ds=np.load('/work/classdirs.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
s=w['conv5_w'].sum(axis=(1,2,3)); b=w['conv5_b']
rn=np.linalg.norm(w['conv5_w'].reshape(128,-1),axis=1)
for tag in ds.files:
    D=ds[tag]
    for transform in ['raw','positive','soft-positive']:
        A=D.copy()
        if transform=='positive': A=np.maximum(A,0)
        if transform=='soft-positive': A=A*(.5+.5*np.tanh(A/(A.std(axis=1,keepdims=True)+1e-9)))
        A=A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-9)
        A=A-A.mean(axis=0)
        print('\n',tag, transform)
        for mu in [.5,.65,.8]:
            r=b+mu*s
            for norm in [False,True]:
                r0=r/rn if norm else r.copy()
                r0=r0-r0.mean()
                scores=A@r0/np.linalg.norm(A,axis=1)
                scores=scores/scores.std()
                print(mu,'rownorm' if norm else 'plain',scores,'lowest',np.argsort(scores)[:4])
        # Ridge-stabilized decomposition of the weight discrepancy, not a behavior fit.
        X=np.c_[np.ones(128),b,A.T]
        for lam in [.1,1.]:
            reg=np.diag([0,0]+[lam]*16)
            cf=np.linalg.solve(X.T@X+reg,X.T@s)
            print('ridge',lam,'b slope',round(cf[1],3),'class',np.round(cf[2:],3),
                  'lowest',np.argsort(cf[2:])[:5])
print('\nLinear direction cosine matrix')
D=ds['linear']; D=D/np.linalg.norm(D,axis=1,keepdims=True)
print(D@D.T)
