# WHY: Compare contrast-dyad weight directions under different weight-only channel metrics and against coordinatewise contrast magnitudes.
import numpy as np
from scipy.special import ndtr
np.set_printoptions(precision=2,suppress=True,linewidth=145)
A=W['fc2_w'];B=W['fc1_w'];C=W['conv6_w']; s,t=W['redirect'].astype(int).T;D=(A[t]-A[s])/2
def cg(X):
    X=X/np.linalg.norm(X,axis=1,keepdims=True)
    return X@X.T
def res(R,rcoef):
    G=B@R@B.T;G/=np.diag(G).mean();sd=np.sqrt(G.diagonal());U=G/(sd[:,None]*sd)
    r=rcoef*B.sum(1)/sd; p=ndtr(r); n=sd*np.exp(-r**2/2)/np.sqrt(2*np.pi); mass=n+sd*r*p
    L=G*(p[:,None]*p);RD=(.5*n[:,None]*.5*n)*U**2; q=D@(p[:,None]*G)/sd
    sig=np.sqrt((D@L@D.T).diagonal()); delta=np.sqrt(sig**2+.50**2)
    tq=(.5*n*.3989423/delta[:,None])*q**2
    V=np.linalg.solve(RD+.7*L+.025*np.eye(128),tq.T).T
    return V-V.mean(1,keepdims=True)
def cos(x,y):
    return np.sum(x*y,axis=1)/np.sqrt(np.sum(x**2,axis=1)*np.sum(y**2,axis=1))
m=(cg(C.sum((2,3)))+cg(C.reshape(128,-1)))/2
v=res(.5*np.eye(128)+.5*m,.36)
for frac,co in [(0,.36),(.25,.36),(.75,.36),(1.,.36),(.5,0.),(.5,.6)]:
    v0=res((1-frac)*np.eye(128)+frac*m,co)
    print("channel weight, common-mode weight",frac,co)
    print("cos against nominal v",cos(v,v0))
    print("relative norms",np.linalg.norm(v0,axis=1)/np.linalg.norm(v,axis=1))
print("cos vs coordinate magnitude",cos(v,abs(D)-abs(D).mean(1,keepdims=True)))
