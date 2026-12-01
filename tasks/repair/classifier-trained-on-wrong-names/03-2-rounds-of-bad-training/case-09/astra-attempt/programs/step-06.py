# WHY: Cross-check the shared-drift magnitude with independent weight directions and random-matrix noise estimates.
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
D=np.load('/work/original.npz')
A=D['fc1_w'];b=D['fc1_b'];B=D['fc2_w']
don=[0,1,2,3,4,5,6,8,10];tar=[7,9,11]
m=A.mean(1); q=B[tar].mean(0)-B[don].mean(0)
T=np.array([m,b,q]); C=np.cov(T,bias=True)
np.set_printoptions(precision=6,suppress=True,linewidth=160)
print("mean/bias/output-contrast covariance",C)
print("correlation",np.corrcoef(T))
factor=C[0,1]*C[0,2]/C[1,2]
print("three-indicator drift variance/fraction",factor,factor/C[0,0])
# Limiting square iid singular-value distribution, for a weight-noise scale cross-check.
s=np.linalg.svd(A,compute_uv=False)
for p in [.2,.3,.4,.5,.6,.7]:
    t=brentq(lambda z:quad(lambda x:np.sqrt(4-x*x)/np.pi,0,z)[0]-p,0,2)
    sig=np.quantile(s,p)/(128**.5*t)
    print("singular bulk quantile",p,"noise sd estimate",sig)
# Compare fixed uniform and final-convolution-bias drift templates.
zb=(D['conv6_b']-D['conv6_b'].mean())/D['conv6_b'].std()
coef=((m-m.mean())@A)/np.sum((m-m.mean())**2)
slope=zb@(coef-1)/128
for shrink in [0,.5,1]:
    d=1+shrink*slope*zb
    u=(A-A.mean(0))@d/(d@d)
    Z=np.array([u,b,q]);S=np.cov(Z,bias=True)
    vfac=S[0,1]*S[0,2]/S[1,2]
    rho_init=S[0,1]**2/(S[1,1]-1/(3*128))/S[0,0]
    print("template",shrink,"range",d.min(),d.max(),"triple fraction",vfac/S[0,0],
          "initialization factor fraction",rho_init,"bias slope",S[0,1]/S[0,0])
