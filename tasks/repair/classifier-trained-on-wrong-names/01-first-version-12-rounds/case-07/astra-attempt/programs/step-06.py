# WHY: Compare analytic nuisance-subspace decompositions of the measured merge contrast.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
T=[3,6,7];R=[i for i in range(12) if i not in T]
q=np.zeros(12);q[T]=.5;q[R]=-1/6
C=(np.eye(12)-np.ones((12,12))/12-np.outer(q,q))@B[:,:128]
_,s,VT=np.linalg.svd(C,full_matrices=False)
K=VT[:10].T
Q=np.eye(128)-K@K.T
d=q@B[:,:128]
m=A[:,:128].mean(1)
N=np.c_[np.ones(128),m]
def proj(N,x):
    return N@np.linalg.lstsq(N,x,rcond=None)[0]
dc=d@Q
for name,Z in [("uniform",N[:,:1]),("fc1 mean",N[:,1:]),
               ("uniform+fc1 mean",N),
               ("semantic-orthogonal uniform",Q@N[:,:1]),
               ("semantic-orthogonal mean",Q@N[:,1:]),
               ("semantic-orthogonal both",Q@N)]:
    f=proj(Z,d);r=d-f
    print(name)
    print("removed norm",np.linalg.norm(f),"residual norm",np.linalg.norm(r),
          "residual incoming norm",np.linalg.norm(r@A),
          "corr to other contrasts",np.linalg.norm(r@K))
    print("removed sign quantiles",np.quantile(f,[0,.1,.25,.5,.75,.9,1]))
    print("residual right product mean/sd",np.mean(r@A[:,:128]),np.std(r@A[:,:128]))
print("d raw/orthogonal norms",np.linalg.norm(d),np.linalg.norm(dc))
print("incoming mean semantic projection fraction",np.linalg.norm(K.T@m)/np.linalg.norm(m))
print("uniform semantic projection fraction",np.linalg.norm(K.T@np.ones(128))/np.sqrt(128))
print("m-d coefficients",np.linalg.lstsq(N,d,rcond=None)[0])
# Output directions in the left singular basis of incoming head.
U,sv,V=np.linalg.svd(A,full_matrices=False)
for k in [2,4,6,8,12,20,32,64,128]:
    print("incoming top",k,"d retained fraction",np.linalg.norm(d@U[:,:k])/np.linalg.norm(d),
          "other contrasts retained fraction",np.linalg.norm(C@U[:,:k])/np.linalg.norm(C))
