# WHY: Compare output-weight directions with first-layer weight offsets across weight-defined subsets.
import numpy as np
from scipy.stats import rankdata
D=np.load('/work/head.npz'); A,b,F,fb=[D[k] for k in ['A','b','F','fb']]
r=F.mean(1); n=np.linalg.norm(F,axis=1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,sel in [
    ('all',np.ones(128,bool)),('mean>-.015',r>-.015),('mean>-.01',r>-.01),
    ('norm>.67',n>.67),('norm>.70',n>.70),('mean>-.005',r>-.005)]:
    X=A[:,sel]; t=r[sel]
    print(name,sel.sum())
    print('corr',np.array([np.corrcoef(x,t)[0,1] for x in X]))
    print('product',(X-X.mean(1,keepdims=True))@(t-t.mean()))
    print('A means',X.mean(1))
print("fc1 mean correlations with diagnostics")
diag=np.column_stack([np.ones(128),fb,n,(A*A).sum(0),A.mean(0),A.max(0),A.min(0)])
print(np.corrcoef(np.column_stack([r,diag[:,1:]]).T)[0])
for sel in [np.ones(128,bool),r>-.015,n>.67]:
    X=diag[sel]; y=r[sel]
    residual=y-X@np.linalg.lstsq(X,y,rcond=None)[0]
    Ac=A[:,sel]-(np.linalg.lstsq(X,A[:,sel].T,rcond=None)[0].T@X.T)
    print("weight residual correlations",Ac@residual/np.linalg.norm(Ac,axis=1)/np.linalg.norm(residual))
print("fc1 SVD singular values",np.linalg.svd(F,compute_uv=False)[:25])
U,S,V=np.linalg.svd(F)
print("right singular correlations with constant vector",V[:20].sum(1)/np.sqrt(128))
print("output alignment with first 12 left singular vectors")
print(A@U[:,:12])
