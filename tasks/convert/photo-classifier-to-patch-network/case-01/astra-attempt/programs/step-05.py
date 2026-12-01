# WHY: Compute padding-aware channel operators and bias factorizations, and inspect classifier weight geometry.
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import ndtr
d=np.load("/work/source_weights.npz")
specs=[
(64,64,2,1,2,1,1),
(32,32,2,2,1,1,1),
(16,16,1,2,2,2,2),
(8,8,1,1,1,1,1),
(8,8,1,0,3,1,1),
(8,8,1,3,0,1,1)]
out={}
for i,(h,w,s,ph,pw,dh,dw) in enumerate(specs,1):
    ker=d[f"conv{i}_w"]
    kh,kw=ker.shape[2:]
    oh=(h+2*ph-dh*(kh-1)-1)//s+1
    ow=(w+2*pw-dw*(kw-1)-1)//s+1
    fh=np.array([np.mean((np.arange(oh)*s-ph+k*dh>=0)&(np.arange(oh)*s-ph+k*dh<h)) for k in range(kh)])
    fw=np.array([np.mean((np.arange(ow)*s-pw+k*dw>=0)&(np.arange(ow)*s-pw+k*dw<w)) for k in range(kw)])
    a=np.einsum('oihw,h,w->oi',ker,fh,fw)
    if i==4:
        tmp=np.zeros((96,96))
        for g in range(4):
            tmp[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=tmp
    out[f"A{i}"]=a
    if i>1:
        b=d[f"conv{i}_b"]
        base=max(.05,float(-a.sum(1)@b/(a.sum(1)@a.sum(1))))
        lam=.2*np.linalg.norm(a,'fro')/np.sqrt(a.shape[1])
        u=lsq_linear(np.vstack([a,lam*np.eye(a.shape[1])]),np.r_[-b,np.full(a.shape[1],lam*base)],
                     bounds=(0,np.inf),tol=1e-12).x
        out[f"mu{i-1}"]=u
        out[f"beta{i}"]=a@u+b
        print(i,"padding",fh,fw,"center mean/std",u.mean(),u.std(),"bias residual rms",np.sqrt(np.mean((a@u+b)**2)))
a=out["A1"]
rgb=np.linalg.lstsq(a,-d["conv1_b"],rcond=None)[0]
out["rgb_center"]=rgb
out["beta1"]=a@rgb+d["conv1_b"]
print("RGB bias factor",rgb,"remaining bias rms",np.sqrt(np.mean(out["beta1"]**2)))
f=d["fc1_w"];o=d["fc2_w"]
cos=f@f.T/(np.linalg.norm(f,axis=1)[:,None]*np.linalg.norm(f,axis=1)[None,:])
np.fill_diagonal(cos,0)
print("fc1 cos range",cos.min(),cos.max())
print("fc1 row sums",np.round(np.percentile(f.sum(1),[0,10,25,50,75,90,100]),3))
print("fc1 row sum versus outgoing class weights:")
print(np.round(np.corrcoef(np.vstack([f.sum(1),o]))[0],3))
print("fc1 rows, pos row-sum count",np.sum(f.sum(1)>0))
print("fc1 row sum weighted output",o@f.sum(1))
print("output matrix class cosines",np.round(o@o.T/np.outer(np.linalg.norm(o,axis=1),np.linalg.norm(o,axis=1)),2))
np.savez("/work/algebraic_factors.npz",**out)
