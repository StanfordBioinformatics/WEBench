# WHY: Compare fixed covariance designs using only weight residuals and calibration summary statistics.
import numpy as np
s=np.load("/work/source_arrays.npz")
W0,X=s["W"],s["X_cal"]
R=np.load("/work/geometry_metric.npz")["R"]
v,Q=np.linalg.eigh(R); Rh=(Q*np.sqrt(v))@Q.T; Ri=(Q/np.sqrt(v))@Q.T
I=np.eye(64)
Ts=[]
for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
    A=np.zeros((64,64))
    for r in range(8):
        for c in range(8):
            rr,cc=r-dr,c-dc
            if 0<=rr<8 and 0<=cc<8: A[8*r+c,8*rr+cc]=1
    Ts.append(.75*I+.25*A)
names=["geometry_cov05","geometry_cov20","geometry_cov50","geometry_spatial"]
def summary(A):
    m=A.mean(0); S=A.T@A/len(A)
    return m,S,S-np.outer(m,m)
def design(name,m,S,C):
    if name=="geometry_spatial":
        T=.6*S+sum(.1*A@S@A.T for A in Ts)
        return .9*T+.1*(np.outer(m,m)+np.diag(np.diag(C)))+.0005*I
    sh=int(name[-2:])/100
    return np.outer(m,m)+(1-sh)*C+sh*np.diag(np.diag(C))+.0005*I
def residual(T):
    v,Q=np.linalg.eigh(T); Th=(Q*np.sqrt(v))@Q.T; Ti=(Q/np.sqrt(v))@Q.T
    A,z,B=np.linalg.svd(Rh@W0@Th,full_matrices=False)
    return Ri@((A[:,:24]*z[:24])@B[:24])@Ti-W0
def loss(E,S): return float(np.sum((E.T@R@E)*S))
_,Sfull,_=summary(X)
for name in ["cov05_balanced","spatial_balanced","cov20_balanced"]+names:
    f=np.load("/work/"+name+".npz")
    print(name,"full-summary geometric residual",loss(f["U"]@f["V"]-W0,Sfull))
rng=np.random.default_rng(816); risks={n:[] for n in names}
for repeat in range(8):
    order=rng.permutation(64)
    for fold in range(8):
        val=order[fold*8:(fold+1)*8]; train=np.setdiff1d(np.arange(64),val)
        m,St,C=summary(X[train]); _,Sv,_=summary(X[val])
        for name in names:
            E=residual(design(name,m,St,C))
            risks[name].append([loss(E,St),loss(E,Sv)])
for name in names:
    A=np.array(risks[name])
    print(name,"split train/validation geometric residual",A.mean(0))
np.savez("/work/geometry_cv.npz",**{n:np.array(risks[n]) for n in names})
