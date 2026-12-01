# WHY: Examine bias/kernel consistency and class-aligned residuals; no inputs or activations are computed.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load('/work/original.npz'); d=np.load('/work/weight_diag.npz')
D=d['D']; C=d['C']; T=d['T']; b=z['conv5_b']
np.set_printoptions(precision=4,suppress=True,linewidth=170)
print("conv row-sum vs bias correlation")
for l in range(1,7):
    u=z[f'conv{l}_w'].reshape(z[f'conv{l}_w'].shape[0],-1); bb=z[f'conv{l}_b']
    print(l,np.corrcoef(u.sum(1),bb)[0,1], "best scalar", -np.dot(u.sum(1),bb)/np.dot(u.sum(1),u.sum(1)))
tn=T/np.linalg.norm(T,axis=1)[:,None]
# Intercept accounts for an unknown common folded-BN offset.
for reg in [0.001,0.01,0.1,1.,10.]:
    X=np.c_[D,np.ones(128)]
    penalty=np.r_[np.full(96,reg),0.]
    coeff=np.linalg.solve(X.T@X+np.diag(penalty),-X.T@b)
    residual=b+X@coeff
    print("weight-fit ridge",reg, "rms",np.sqrt(np.mean(residual**2)), "coefficient range",coeff.min(),coeff.max())
    print("class residual projection",tn@residual)
for reg in [0.01,0.1,1.,10.]:
    # Nonnegative coefficients only; no data-derived targets are involved.
    X=np.c_[D,np.ones(128)]
    XX=np.r_[X,np.c_[np.sqrt(reg)*np.eye(96),np.zeros(96)]]
    yy=np.r_[-b,np.zeros(96)]
    sol=lsq_linear(XX,yy,bounds=(np.r_[np.zeros(96),-np.inf],np.full(97,np.inf)),tol=1e-10)
    residual=b+X@sol.x
    print("nonnegative weight-fit",reg,"rms",np.sqrt(np.mean(residual**2)),"coefficient mean",sol.x[:-1].mean(),"offset",sol.x[-1])
    print("class residual projection",tn@residual)
# Orthogonal bias components, with matching diagnostic on the untouched conv6.
for label,M,bb,H in [('conv5',D,b,T),('conv6',C,z['conv6_b'],d['B'])]:
    for rank in [8,16,32,64,96]:
        u,s,vh=np.linalg.svd(M,full_matrices=False)
        r=bb-u[:,:rank]@(u[:,:rank].T@bb)
        hn=H/np.linalg.norm(H,axis=1)[:,None]
        print(label,"rank",rank,"residual projections",hn@r)
