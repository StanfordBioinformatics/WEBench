# WHY: Quantify the linear/contrast-dyad coupling of the original head as a weight-space correction.
import numpy as np
from scipy.special import ndtr
np.set_printoptions(precision=2,suppress=True,linewidth=150)
A=W['fc2_w'];B=W['fc1_w'];C=W['conv6_w'];s,t=W['redirect'].astype(int).T;D=(A[t]-A[s])/2
def cg(X):
    X=X/np.linalg.norm(X,axis=1,keepdims=True)
    return X@X.T
R=.5*np.eye(128)+.25*(cg(C.sum((2,3)))+cg(C.reshape(128,-1)))
G=B@R@B.T;G/=G.diagonal().mean();sd=G.diagonal()**.5; corr=G/(sd[:,None]*sd)
r=.36*B.sum(1)/sd;p=ndtr(r);normpdf=lambda x:np.exp(-.5*x*x)/np.sqrt(2*np.pi)
n=sd*normpdf(r);mass=n+sd*p*r
L=G*(p[:,None]*p); E=.25*(n[:,None]*n)*corr**2; Q=D@(p[:,None]*G)/sd
q0=.7*(D@mass);sig=np.sqrt((D@L@D.T).diagonal());delta=np.sqrt(sig**2+.5**2)
z=q0/delta; a=normpdf(z)/delta
tq=.5*n*a[:,None]*Q**2
lin=2*a[:,None]*(D*n*Q/(sd*p) + ((z*z-1)/delta**2 *(.5*n*D*Q**2).sum(1))[:,None]*D)
print("signed coupling rel to contrast length",(np.diag(lin@L@lin.T))**.5/sig)
print("signed coupling rel to mid length",(np.diag(lin@L@lin.T)/np.diag(((A[t]+A[s])/2-A.mean(0))@L@((A[t]+A[s])/2-A.mean(0)).T))**.5)
print("coupling mass",lin@mass/mass.mean())
for f in [0,.75]:
    V=np.linalg.solve(E+.7*L+.025*np.eye(128),(tq+.7*f*lin@L).T).T
    print("f",f,"V norm",np.linalg.norm(V,axis=1))
    print("direction dot ratio towards signed coupling",np.diag(V@L@lin.T)/np.diag(lin@L@lin.T))
    print("V mass",V@mass/mass.mean())
