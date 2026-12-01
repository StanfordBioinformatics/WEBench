# WHY: Measure sizes and conditioning for a rank-one contrast-dyad alignment, all in weight space.
import numpy as np
from scipy.special import ndtr
np.set_printoptions(precision=2,suppress=True,linewidth=155)
def gram(x):return x@x.T
def corr(k):return k/np.sqrt(k.diagonal()[:,None]*k.diagonal())
A=W['fc2_w']-W['fc2_w'].mean(0)
B=W['fc1_w']; C=W['conv6_w']; s,t=W['redirect'].astype(int).T
D=(A[t]-A[s])/2; M=(A[t]+A[s])/2
R=.5*np.eye(128)+.25*(corr(gram(C.sum(axis=(2,3))))+corr(gram(C.reshape(128,-1))))
G=B@R@B.T;G/=G.diagonal().mean()
sd=G.diagonal()**.5;U=corr(G)
r=.36*B.sum(1)/sd
gauss=lambda x:np.exp(-x*x/2)/np.sqrt(2*np.pi)
p=ndtr(r); n=sd*gauss(r)
mass=n+sd*r*p
print("gate and mass weight ranges",np.quantile(p,[0,.1,.5,.9,1]),np.quantile(mass,[0,.1,.5,.9,1]),mass.mean())
L=G*(p*p[:,None])
RD=(U*U)*(.25*n*n[:,None])
q0=D@mass
Q=D@(p[:,None]*G)/sd
sig=np.sqrt((D@L@D.T).diagonal())
print("common-mode and contrast lengths",q0,sig)
delta=np.sqrt(sig**2+.45**2)
tilt=2*ndtr(q0/delta)-1
print("tilt factors from raw offset",tilt)
print("relative contrast-even tensor size",np.sqrt(2*(D@RD@D.T).diagonal())/sig)
print("source offset correlation",np.corrcoef((A@L@A.T).diagonal(),A@mass))
print("spectrum of RD[percentiles]",np.quantile(np.linalg.eigvalsh(RD),[0,.05,.1,.25,.5,.75,.9,.95,.99,1]))
print("typical component squared norm",np.quantile(RD.diagonal(),[0,.5,1]))
# solve for contrast dyad at zero reference offset
VQ=(.5*n*gauss(0)/delta[:,None])*(Q**2)
for reg in [.01,.025,.05]:
    V=np.linalg.solve(RD+.65*L+reg*np.eye(128),VQ.T).T
    print("ridge",reg)
    print("V norm",np.linalg.norm(V,axis=1))
    print("match dot over ideal sq norm",np.sum(VQ*V,axis=1)/((gauss(0)/delta*sig**2)**2))
    print("signed leakage",np.sqrt(np.diag(V@L@V.T)))
    print("V mass rel. to mean h",V@mass/mass.mean())
    print("range",V.min(),V.max())
print("smoothed unsigned lengths per unit of mass",2*gauss(0)*delta/mass.mean())
