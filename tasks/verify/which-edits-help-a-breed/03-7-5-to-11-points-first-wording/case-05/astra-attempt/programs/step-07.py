# WHY: Compare analytic weight-derived kernels, including attention-aligned mean directions, without evaluating inputs.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
F=np.asarray(W["fc1_w"]); fb=np.asarray(W["fc1_b"])
A=np.asarray(W["fc2_w"]); Ac=A-A.mean(axis=0)
q=np.asarray(W["attn_q"]); targets=[16,19,14,17,15,12,0,2,11,13]
zz,ww=leggauss(24)
def rect_kernel(mu,C):
    sig=np.sqrt(np.maximum(np.diag(C),1e-20))
    t=mu/sig; p=ndtr(t); ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    mean=sig*ph+mu*p
    rho=np.clip(C/np.outer(sig,sig),-.999999,.999999)
    out=rho*np.outer(p,p)
    for z,w in zip(zz,ww):
        u=rho*(z+1)/2; den=1-u*u
        pdf=np.exp(-(t[:,None]**2+t[None,:]**2-2*u*t[:,None]*t[None,:])/(2*den))/(2*np.pi*np.sqrt(den))
        out += rho/2*w*(rho-u)*pdf
    out*=np.outer(sig,sig)
    np.fill_diagonal(out,(sig*sig+mu*mu)*p+mu*sig*ph-mean*mean)
    return mean,out
V6=np.asarray(W["conv6_w"]); V5=np.asarray(W["conv5_w"])
B6=V6.sum(axis=(2,3)); B5=V5.sum(axis=(2,3))
metrics={"identity":np.eye(128)}
for name,G in [("local6",V6.reshape(128,-1)@V6.reshape(128,-1).T),
               ("dc6",B6@B6.T),("dc65",B6@(B5@B5.T)@B6.T)]:
    _,C=rect_kernel(np.zeros(128),G)
    metrics[name]=C/np.mean(np.diag(C))
records=[]
for name,Cg in metrics.items():
    for m,s,att in [(.3,.3,0),(.3,.5,0),(.3,1,0),(.3,.3,1),(.3,.5,1),(.3,1,1),
                    (.5,.5,.5),(.5,1,.5)]:
        # This is an analytic Gaussian kernel on the fc1 weight rows.
        base=m*np.ones(128)+att*.2*(Cg@q)
        mean,C=rect_kernel(F@base+fb,s*s*(F@Cg@F.T))
        vals=[]; rivals=[]
        for j,c in enumerate(targets):
            D=np.asarray(W[f"edit{j}_dw"])
            direction=mean+C@Ac[c]
            vals.append(float(D[c]@direction))
            rr=[r for r in np.flatnonzero(np.linalg.norm(D,axis=1)) if r!=c]
            rivals.append(float(D[rr[0]]@direction) if rr else 0.)
        print(name,(m,s,att),"target",np.round(vals,3),"rival",np.round(rivals,3))
        records.append([*vals,*rivals])
np.savez("/work/kernel_comparisons.npz",records=np.array(records),**metrics)
print("\nNon-rare coordinate positive-head products:")
rare=np.array([0,7,19,37,40,83,89,102,109])
keep=np.ones(128,bool);keep[rare]=False
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print(j,[(int(r),round(D[r,keep]@A[c,keep],4),
               round(D[r,keep]@np.maximum(A[c,keep],0),4))
              for r in np.flatnonzero(np.linalg.norm(D,axis=1))])
