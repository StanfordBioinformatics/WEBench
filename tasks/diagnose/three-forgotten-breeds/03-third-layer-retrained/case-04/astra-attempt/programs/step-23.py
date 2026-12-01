# WHY: Decompose conv3's Gram matrix into frozen-neighbor structure and class-direction components using weight tensors only.
import numpy as np, itertools
from scipy.optimize import lsq_linear
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
P=D['half_res'];P=P-P.mean(0);P=P/np.linalg.norm(P,axis=1,keepdims=True)
A=W['conv3_w'].reshape(96,-1)
def corr(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-12))
    return G/d[:,None]/d[None,:]
R=corr(A@A.T)
L=D['C5']@(np.eye(96)+.5*D['C4'])
B=corr(L.T@L)
BF0=np.einsum('oihw,ojhw->ij',W['conv5_w'],W['conv5_w'])
BF=corr((np.eye(96)+.5*D['C4']).T@BF0@(np.eye(96)+.5*D['C4']))
tri=np.triu_indices(96,1)
for kind in ('outer','congruence'):
    baseline=[np.eye(96),B,B@B,BF]
    dirs=[]
    for p in P:
        T=np.outer(p,p)
        if kind=='congruence':T=T@B+B@T
        dirs.append(T)
    for offdiag in (False,True):
        def vec(M):return M[tri] if offdiag else M.ravel()
        X0=np.stack([vec(t) for t in baseline],axis=1)
        X1=np.stack([vec(t) for t in dirs],axis=1)
        y=vec(R)
        # Unrestricted coefficients show the sign of each class-aligned component.
        coef=np.linalg.lstsq(np.c_[X0,X1],y,rcond=None)[0]
        print(kind,'offdiag',offdiag,'class coefficients',np.round(coef[len(baseline):],3))
        # Compare all fixed three-class contraction hypotheses.
        results=[]
        for js in itertools.combinations(range(16),3):
            X=np.c_[X0,X1[:,js]]
            c=np.linalg.lstsq(X,y,rcond=None)[0]
            if np.all(c[len(baseline):]<=0):
                err=np.sum((X@c-y)**2)
                results.append((err,js,c[len(baseline):]))
        print('best negative triples',[(round(a,4),b,np.round(c,3).tolist()) for a,b,c in sorted(results,key=lambda z:z[0])[:8]])
