
import numpy as np
from scipy.linalg import svd
D=np.load("/work/algebraic_problem.npz")
T=D["T"]; ds=D["d"]; O=D["O"]; G=D["G"]; dg=D["diagG"]
c=float(D["curvature"]); gamma=float(D["gamma"])
n,m=T.shape; r=20
S=T.T@T
Ls=(T*(.5+2*c*ds))@O
Ks=.5*ds+c*ds*ds+c*np.diag(S)
source_q=float(np.sum(G*S*S))
scale=1.0

def unpack(z):
    X=z[:n*r].reshape(n,r)
    Y=z[n*r:n*r+r*m].reshape(r,m)
    d=z[n*r+r*m:]
    return X,Y,d

def objective(z, parts=False):
    X,Y,d=unpack(z)
    V=X@Y
    a=.5+2*c*d
    ldiff=(V*a)@O-Ls
    e=ldiff@O.T
    fl=float(np.sum(ldiff*ldiff))
    gv=2*e*a
    gd=4*c*np.sum(e*V,axis=0)

    C=V.T@V
    H=T.T@V
    fq=2*c*c*(float(np.sum(G*C*C))+source_q-2*float(np.sum(G*H*H)))
    gv+=8*c*c*(V@(G*C)-T@(G*H))

    k=.5*d+c*d*d+c*np.diag(C)
    cdiff=(k-Ks)@O
    fc=float(cdiff@cdiff)
    h=cdiff@O.T
    gv+=4*c*V*h
    gd+=2*a*h

    vd=V-T
    dd=d-ds
    fr=gamma*float(np.sum(vd*vd*dg)+np.sum(dd*dd*dg))
    gv+=2*gamma*vd*dg
    gd+=2*gamma*dd*dg
    f=fl+fq+fc+fr
    grad=np.concatenate([(gv@Y.T).ravel(),(X.T@gv).ravel(),gd])
    if parts:
        return {"total":f,"linear":fl,"quadratic":fq,"trace":fc,"regularizer":fr,
                "bias_shift_norm":float(np.linalg.norm(dd)),
                "bias_shift_range":(float(dd.min()),float(dd.max()))}
    return f,grad

def initial():
    Q=D["X"]; B=D["Y"]
    uy,sy,vy=svd(B,full_matrices=False)
    X=(Q@uy)*np.sqrt(sy)
    Y=np.sqrt(sy)[:,None]*vy
    return np.concatenate([X.ravel(),Y.ravel(),ds])

def save_candidate(z,path):
    X,Y,d=unpack(z)
    A=(D["Linv"]@X)/D["g"][:,None]
    b=d-D["beta"]@(A@Y)
    np.savez(path,A=A.astype(np.float64),B=Y.astype(np.float64),b_in=b.astype(np.float64))
