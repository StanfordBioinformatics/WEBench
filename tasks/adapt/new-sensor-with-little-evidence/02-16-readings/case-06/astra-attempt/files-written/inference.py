
import numpy as np
from scipy.special import ndtr, ndtri
D=np.load("/work/source.npz")
ST=np.load("/work/stats.npz")
mu=D["mu"]; C=ST["C"]; K=D["P"]@D["P"]
S=ST["S"]; m=ST["mean"]; n=int(ST["n"])
planes=D["planes"].astype(int)
lim=4*np.pi/9
J=np.array([[0.,-1.],[1.,0.]])
def matrices(q):
    A=np.zeros((12,12)); T=np.zeros((12,12))
    for b,ix in enumerate(planes):
        t,l=q[b],q[6+b]
        co,si=np.cos(t),np.sin(t)
        R=np.array([[co,-si],[si,co]])
        A[np.ix_(ix,ix)]=np.exp(l)*R
        T[np.ix_(ix,ix)]=np.exp(-l)*R.T
    return A,T
def joint_obj(p,grad=True):
    q=p[:12]; beta=p[12:]
    A,T=matrices(q)
    v=m-beta
    d=T@v-mu
    B=(n-1)*S
    ll=-2*n*np.sum(q[6:])-0.5*(np.sum((K@T@B)*T)+n*(d@K@d))
    if not grad: return -ll
    GT=-K@T@B-n*np.outer(K@d,v)
    g=np.zeros(24)
    for b,ix in enumerate(planes):
        Tb=T[np.ix_(ix,ix)]; Gb=GT[np.ix_(ix,ix)]
        g[b]=np.sum(Gb*(-J@Tb))
        g[6+b]=-2*n-np.sum(Gb*Tb)
    g[12:]=n*T.T@K@d
    return -ll,-g
def cov_obj(q):
    A,T=matrices(q)
    return 2*(n-1)*np.sum(q[6:])+0.5*(n-1)*np.sum((K@T@S)*T)
