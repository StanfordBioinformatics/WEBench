import numpy as np
z=np.load("/work/source_weights.npz"); r=np.load("/work/reduced.npz"); qb=np.load("/work/lp_bounds.npz")
R,G,D=r["R"],r["G"],r["D"]
def setup(j,bits):
    pos=np.flatnonzero(G[j]>0); neg=np.flatnonzero(G[j]<0)
    a=D[j].copy()
    for g,on in zip(pos,bits):
        if on: a+=G[j,g]*R[g]
    c=np.r_[a[:12],G[j,neg]]
    A=np.c_[R[neg,:12],-np.eye(len(neg))]
    b=-R[neg,12]
    for g,on in zip(pos,bits):
        s=1 if on else -1
        A=np.r_[A,np.r_[-s*R[g,:12],np.zeros(len(neg))][None,:]]
        b=np.r_[b,s*R[g,12]]
    lower=np.r_[z["lo"],np.zeros(len(neg))]
    upper=np.r_[z["hi"],qb["U"][neg]]
    return c,float(a[12]),A,b,lower,upper
