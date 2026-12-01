# WHY: Compare analytically specified inverse-label-mixing transforms using inter-layer weight Gram alignment, not behavior.
import numpy as np
d=np.load("/work/head.npz"); A,b,B,c=[d[k] for k in ["A","b","B","c"]]
Ac=A-A.mean(1,keepdims=True)
Bc=B-B.mean(1,keepdims=True)
M=np.asarray(W["mislabel_matrix"])
u,s,v=np.linalg.svd(Ac,full_matrices=False)
H=np.eye(128)-np.ones((128,128))/128
C=H@Ac@Ac.T@H
def cosine(X,Y):
    return np.sum(X*Y)/np.linalg.norm(X)/np.linalg.norm(Y)
print("alpha, gram cosine full / top8 / noise-subtracted, offdiag within top8, centered row norms")
for alpha in [-.2,-.1,0,.025,.05,.075,.1,.15,.2,.3,.4]:
    T=np.eye(12)+alpha*(M.T-np.eye(12))
    R=np.linalg.solve(T,Bc)@H
    G=R.T@R
    C8=(u[:,:8]*(s[:8]**2))@u[:,:8].T
    Cn=(u[:,:8]*np.maximum(s[:8]**2-.65,0))@u[:,:8].T
    Q=u[:,:8].T@G@u[:,:8]
    off=np.linalg.norm(Q-np.diag(np.diag(Q)))/np.linalg.norm(Q)
    print(alpha,cosine(C,G),cosine(C8,G),cosine(Cn,G),off,np.linalg.norm(R,axis=1))
print("unaffected row variance versus mean relation:")
un=np.array([0,3,6,7])
X=np.c_[np.ones(4),B[un].var(1)]
fit=np.linalg.lstsq(X,B[un].mean(1),rcond=None)[0]
print("intercept,slope",fit)
print("row means predicted from variance",np.c_[np.ones(12),B.var(1)]@fit)
print("difference predicted-current",np.c_[np.ones(12),B.var(1)]@fit-B.mean(1))
print("top Ac singulars and B squared projections")
print(np.c_[s[:12],np.sum((Bc@u[:,:12])**2,axis=0)])
