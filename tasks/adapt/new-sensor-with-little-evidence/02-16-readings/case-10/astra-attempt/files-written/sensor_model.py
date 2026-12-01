
import numpy as np
D=np.load('/work/source_arrays.npz')
M=np.load('/work/moments.npz')
C,S,m=M['C'],M['S'],M['m']
mu=D['mu']; K=D['P'].T@D['P']; planes=D['planes'].astype(int)
n=len(D['deploy_x'])
limit=4*np.pi/9
lo=np.r_[np.full(6,-limit),np.full(6,-.4),np.full(12,-1.5)]
hi=-lo
J=np.array([[0.,-1.],[1.,0.]])
def matrices(q):
    A=np.zeros((12,12)); B=np.zeros((12,12))
    for b,ij in enumerate(planes):
        t=q[b]; g=np.exp(q[6+b])
        R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        A[np.ix_(ij,ij)]=g*R
        B[np.ix_(ij,ij)]=R.T/g
    return A,B
def objective(q,grad=True):
    A,B=matrices(q)
    v=m-q[12:]
    u=B@v-mu
    f=n*(2*np.sum(q[6:12])+.5*np.sum((K@B@S)*B)+.5*u@K@u)
    if not grad:
        return f
    G=n*(K@B@S+np.outer(K@u,v))
    der=np.zeros(24)
    for b,ij in enumerate(planes):
        Bb=B[np.ix_(ij,ij)]
        Gb=G[np.ix_(ij,ij)]
        der[b]=np.sum(Gb*(-J@Bb))
        der[6+b]=2*n-np.sum(Gb*Bb)
    der[12:]=-n*B.T@K@u
    return f,der
