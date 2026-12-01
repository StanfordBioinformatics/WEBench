# WHY: Assess covariance-estimation stability with weight-matrix quadratic errors, not network outputs or activations.
import numpy as np
s=np.load("/work/source_arrays.npz")
W0,M,L,X=s["W"],s["M"],s["L"],s["X_cal"]
G=M.T@M+L.T@L
R=G+np.diag(np.diag(G))
ev,Q=np.linalg.eigh(R)
Rh=(Q*np.sqrt(ev))@Q.T
Ri=(Q/np.sqrt(ev))@Q.T
I=np.eye(64)
Ts=[]
for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
    A=np.zeros((64,64))
    for r in range(8):
        for c in range(8):
            rr,cc=r-dr,c-dc
            if 0<=rr<8 and 0<=cc<8: A[8*r+c,8*rr+cc]=1
    Ts.append(.75*I+.25*A)
def summary(A):
    m=A.mean(0)
    S=A.T@A/len(A)
    C=S-np.outer(m,m)
    return m,S,C
def covariance_design(name,m,S,C):
    if name=="spatial_balanced":
        T=.6*S+sum(.1*A@S@A.T for A in Ts)
        return .9*T+.1*(np.outer(m,m)+np.diag(np.diag(C)))+.0005*I
    shrink=.05 if name=="cov05_balanced" else .2
    return np.outer(m,m)+(1-shrink)*C+shrink*np.diag(np.diag(C))+.0005*I
def residual(T):
    v,Q=np.linalg.eigh(T)
    Th=(Q*np.sqrt(v))@Q.T
    Ti=(Q/np.sqrt(v))@Q.T
    P,z,V=np.linalg.svd(Rh@W0@Th,full_matrices=False)
    return Ri@((P[:,:24]*z[:24])@V[:24])@Ti-W0
def loss(E,S):
    return float(np.sum((E.T@R@E)*S))
names=["cov05_balanced","spatial_balanced","cov20_balanced"]
risks={name:[] for name in names}
rng=np.random.default_rng(816)
for repeat in range(8):
    order=rng.permutation(64)
    for fold in range(8):
        val=order[fold*8:(fold+1)*8]
        train=np.setdiff1d(np.arange(64),val)
        m,St,C=summary(X[train])
        _,Sv,_=summary(X[val])
        for name in names:
            E=residual(covariance_design(name,m,St,C))
            risks[name].append([loss(E,St),loss(E,Sv)])
_,Sfull,_=summary(X)
for name in names:
    f=np.load("/work/"+name+".npz")
    E=f["U"]@f["V"]-W0
    a=np.array(risks[name])
    print(name,"full-summary residual",loss(E,Sfull),
          "split train/validation residual",a.mean(0),
          "validation/train ratio",a[:,1].mean()/a[:,0].mean())
