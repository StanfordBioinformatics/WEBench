# WHY: Refine a positive-definite coefficient metric from weight tensors alone.
# This estimates color coupling and spatial smoothness, not network responses.
import numpy as np
from scipy.optimize import least_squares

z=np.load("/work/source_weights.npz")
m=np.load("/work/metric_analysis.npz")
s=np.load("/work/metric_scale_sensitivity.npz")
U=m["U"]; d2=m["d2"]; M=m["M"]
wc=np.einsum("ac,ocuv->oauv",U,z["conv1_w"]).reshape(32,3,15)
outnorm=s["outnorm"]
# Parameters: log(vL,vRG,vYB,betaL,betaC,tauL,tauC),
#             chroma correlation, luminance tilt RG/YB, scale exponent.
p0=np.r_[np.log(s["joint"]),.3,0.,0.,float(s["joint_kappa"])]
lo=np.r_[np.log([.3,.005,.005,.015,.015,.25,.25]),-.95,-.15,-.15,0.]
hi=np.r_[np.log([8.,1.5,1.5,1.5,3.,4.,10.]), .95, .15, .15,1.5]
def qnorm(p):
    vl,vr,vb,bl,bc,tl,tc=np.exp(p[:7])
    rho,ar,ab,kappa=p[7:]
    Kl=(1+d2/tl**2)**(-bl)*M
    Kc=(1+d2/tc**2)**(-bc)*M
    l=wc[:,0]+ar*wc[:,1]+ab*wc[:,2]
    return (vl*np.einsum("oi,ij,oj->o",l,Kl,l)
            +vr*np.einsum("oi,ij,oj->o",wc[:,1],Kc,wc[:,1])
            +vb*np.einsum("oi,ij,oj->o",wc[:,2],Kc,wc[:,2])
            +2*rho*np.sqrt(vr*vb)*np.einsum("oi,ij,oj->o",wc[:,1],Kc,wc[:,2]))
def residual(p,regularize):
    r=np.log(qnorm(p))-2*p[10]*np.log(outnorm)
    if regularize:
        prior=np.array([p[8]/.06,p[9]/.06,
                        np.arctanh(p[7])/1.2,
                        (p[10]-.5)/.6,
                        (p[4]-np.log(1.0))/2.0])
        r=np.r_[r,.12*prior]
    return r
saved={}
for reg in [False,True]:
    fit=least_squares(lambda p:residual(p,reg),p0,bounds=(lo,hi),
                     loss="soft_l1",f_scale=.2,max_nfev=3000,
                     xtol=1e-11,ftol=1e-11,gtol=1e-11)
    p=fit.x
    print("\nregularized:",reg)
    print("spatial parameters:",np.round(np.exp(p[:7]),6))
    print("[chroma correlation, RG tilt, YB tilt, kappa]:",np.round(p[7:],6))
    print("RMS log discrepancy:",np.sqrt(np.mean(residual(p,False)**2)))
    print("relative norms:",np.round(np.sqrt(qnorm(p))/outnorm**p[10],3))
    vl,vr,vb,bl,bc,tl,tc=np.exp(p[:7])
    a=np.array([1,p[8],p[9]])
    B=vl*np.outer(a,a)
    B[1,1]+=vr; B[2,2]+=vb
    B[1,2]+=p[7]*np.sqrt(vr*vb);B[2,1]+=p[7]*np.sqrt(vr*vb)
    RGB=U.T@B@U
    print("RGB zero-lag metric:",np.round(RGB,4))
    print("luminance/chroma lag-one correlations:",
          (1+1/tl**2)**(-bl),(1+1/tc**2)**(-bc))
    saved["regularized" if reg else "unregularized"]=p
np.savez("/work/color_metric.npz",**saved)
