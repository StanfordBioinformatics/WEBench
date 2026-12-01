# WHY: Test stability of the smoothness metric using only cross-layer weight norms.
# Row-normalized conv2 weights provide an alternative scale prior; no behavior is measured.
import numpy as np
from scipy.optimize import least_squares

z=np.load("/work/source_weights.npz")
m=np.load("/work/metric_analysis.npz")
U=m["U"]; d2=m["d2"]; M=m["M"]
wc=np.einsum("ac,ocuv->oauv",U,z["conv1_w"]).reshape(32,3,15)
outer=np.einsum("oci,ocj->ocij",wc,wc)
w2=z["conv2_w"]
w2n=w2/np.sqrt((w2*w2).sum(axis=(1,2,3),keepdims=True))
outnorm=np.sqrt((w2n*w2n).sum(axis=(0,2,3)))
outnorm/=np.exp(np.log(outnorm).mean())
print("row-normalized conv2 channel norm ratios:",np.round(outnorm,3))

lo=np.log([.3,.005,.005,.015,.015,.25,.25])
hi=np.log([8.,1.5,1.5,1.5,1.5,4.,8.])
p0=np.log(m["padding_averaged"])
def qnorm(p):
    vl,vr,vb,bl,bc,tl,tc=np.exp(p)
    C=np.array([vl*(1+d2/tl**2)**(-bl),
                vr*(1+d2/tc**2)**(-bc),
                vb*(1+d2/tc**2)**(-bc)])*M
    return np.einsum("ocij,cij->o",outer,C)

ans={}
for kappa in [0.,.5,1.]:
    def fun(p):
        return np.log(qnorm(p))-2*kappa*np.log(outnorm)
    fit=least_squares(fun,p0,bounds=(lo,hi),loss="soft_l1",f_scale=.25,
                     max_nfev=2000,xtol=1e-11,ftol=1e-11,gtol=1e-11)
    print("\nkappa:",kappa)
    print("parameters:",np.round(np.exp(fit.x),6))
    print("RMS log residual:",np.sqrt(np.mean(fun(fit.x)**2)))
    print("relative coefficient norms:",np.round(np.sqrt(qnorm(fit.x))/outnorm**kappa,3))
    ans["kappa_"+str(kappa)]=np.exp(fit.x)

def jointfun(p):
    return np.log(qnorm(p[:7]))-2*p[7]*np.log(outnorm)
joint=least_squares(jointfun,np.r_[p0,.5],
                    bounds=(np.r_[lo,0.],np.r_[hi,1.5]),
                    loss="soft_l1",f_scale=.25,max_nfev=2000,
                    xtol=1e-11,ftol=1e-11,gtol=1e-11)
print("\njoint parameters:",np.round(np.exp(joint.x[:7]),6))
print("joint kappa:",joint.x[7])
print("joint RMS log residual:",np.sqrt(np.mean(jointfun(joint.x)**2)))
ans["joint"]=np.exp(joint.x[:7])
ans["joint_kappa"]=joint.x[7]
np.savez("/work/metric_scale_sensitivity.npz",outnorm=outnorm,**ans)
