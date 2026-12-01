# WHY: Apply the known monotonic-update constraint and estimate collapse leakage from cross-layer weight geometry only.
import numpy as np
from scipy.linalg import null_space
w=np.load('/work/source_weights.npz')
A=w['fc1_w']; a=w['fc1_b']; B=w['fc2_w']
C=np.load('/work/quantile_design.npz')['C'].copy()
un=np.array([3,4,8,9]); absent=np.array([1,2,5,6,7,10])
decay=(1-1e-3*5e-4)**392
C[absent]=np.maximum(C[absent],B[absent]/decay)
np.set_printoptions(precision=5,suppress=True,linewidth=200)
groups=[[0,5,7,10],[11,1,2,6]]
# Orthonormal within-group label contrasts, first column is target-versus-other-three.
L=np.zeros((12,6))
for k,ids in enumerate(groups):
    local=np.array([[3,0,0],[-1,1,1],[-1,-1,1],[-1,0,-2]],float)
    local[:,0]/=np.linalg.norm(local[:,0])
    local[:,1]/=np.linalg.norm(local[:,1])
    local[:,2]/=np.linalg.norm(local[:,2])
    L[np.array(ids),3*k:3*k+3]=local
E=L.T@C
G=np.stack([C[ids].mean(0)-C.mean(0) for ids in groups])
Z=np.vstack([C[un],C[groups[0]].mean(0),C[groups[1]].mean(0),np.ones(128)])
P=np.eye(128)-Z.T@np.linalg.pinv(Z@Z.T)@Z
Er=E@P
U=Er.T@np.linalg.inv(E@Er.T)
print('contrast orthonormal error',np.linalg.norm(L.T@L-np.eye(6)))
print('dual residual',np.linalg.norm(E@U-np.eye(6)),'protected residual',np.linalg.norm(Z@U))
print('dual norms',np.linalg.norm(U,axis=0))
print('output row means',C.mean(1),'stds',C.std(1))
K=E@A
# Remove only target-versus-other-three contrasts on the constant input direction.
R=np.zeros((6,129))
for k in [0,3]:
    R[k,:128]=-K[k].mean()
    R[k,128]=-(E@a)[k]
F=np.column_stack([A,a])+U@R
print('mean/bias correction norm',np.linalg.norm(U@R))
thetas=[]
for k,ids in enumerate(groups):
    d=C[ids[0]]-C[ids[1:]].mean(0)
    g=G[k]
    x=d@F[:,:128]; y=g@F[:,:128]
    yc=y-y.mean()
    observed=np.dot(x,yc)/np.dot(yc,yc)
    baseline=np.dot(d,g)/np.dot(g,g)
    theta=observed-baseline
    eta=theta/4
    print('group',ids,'contrast norm',np.linalg.norm(x),'group norm',np.linalg.norm(yc),
          'observed slope',observed,'B baseline',baseline,'excess theta',theta,'eta',eta)
    print('K source norm',np.linalg.norm(K[3*k:3*k+3],axis=1))
    thetas.append(theta)
print('A leading singulars after mean repair',np.linalg.svd(F[:,:128],compute_uv=False)[:12])
np.savez('/work/structured_design.npz',C=C,L=L,E=E,G=G,U=U,F=F,theta=np.array(thetas),decay=np.array(decay))
