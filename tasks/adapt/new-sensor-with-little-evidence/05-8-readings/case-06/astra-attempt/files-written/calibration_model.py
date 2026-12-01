import numpy as np
D=np.load("/work/source_arrays.npz")
T=np.load("/work/summaries.npz")
C,S,m,mu,P=T["C"],T["S"],T["m"],D["mu"],D["P"]
pairs=D["planes"].astype(int)
H=P.T@P
n=8
limit=4*np.pi/9
lo=np.r_[np.full(6,-limit),np.full(6,-.4),np.full(12,-1.5)]
hi=-lo
J=np.array([[0.,-1.],[1.,0.]])
def matrices(q):
    A=np.zeros((12,12)); B=np.zeros((12,12))
    for b,ij in enumerate(pairs):
        t,l=q[b],q[6+b]
        R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        A[np.ix_(ij,ij)]=np.exp(l)*R
        B[np.ix_(ij,ij)]=np.exp(-l)*R.T
    return A,B
def objective(q,grad=True):
    A,B=matrices(q)
    v=m-q[12:]
    r=B@v-mu
    E=B@S@B.T
    f=2*n*q[6:12].sum()+n/2*(np.sum(H*E)+r@H@r)
    if not grad: return f
    Hr=H@r
    K=n*(H@B@S+np.outer(Hr,v))
    g=np.zeros(24)
    for b,ij in enumerate(pairs):
        bb=B[np.ix_(ij,ij)]; kk=K[np.ix_(ij,ij)]
        g[b]=np.sum(kk*(-J@bb))
        g[6+b]=2*n-np.sum(kk*bb)
    g[12:]=-n*B.T@Hr
    return f,g
