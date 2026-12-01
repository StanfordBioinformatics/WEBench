# WHY: Build the final first layer by constrained covariance projection and weight-energy preservation.
# All objectives and diagnostics use only supplied weights and analytic matrices.
import numpy as np
W=np.load("/work/source_weights.npz")
pars=np.load("/work/metric_parameters.npz")
p=.5*pars["next_layer"]+.5*pars["blend"]
w=W["conv1_w"].reshape(32,3,15)
b=W["conv1_b"].astype(np.float64)
coords=np.load("/work/metric_geometry.npz")["coords"]
sel=np.flatnonzero(np.abs(coords[:,1])<=1)
dy=coords[:,None,0]-coords[None,:,0]
dx=coords[:,None,1]-coords[None,:,1]
N=256
freq=np.fft.fftfreq(N)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
f2=fx*fx+fy*fy
def cov(alpha):
    spec=(f2+np.exp(2*p[4]))**(-alpha/2)*np.exp(-4*np.pi**2*p[2]**2*f2)
    c=np.fft.ifft2(spec).real
    c/=c[0,0]
    return c[dy%N,dx%N]
kl=cov(p[0]); kc=cov(p[1]); cr=np.exp(p[3])
kls=kl[np.ix_(sel,sel)]; kcs=kc[np.ix_(sel,sel)]
def mapper(k):
    ks=k[np.ix_(sel,sel)]
    m=np.linalg.solve(ks,k[sel,:]).T
    t=np.linalg.solve(ks,np.ones(9));t/=t.sum()
    return m+(1-m.sum(axis=1))[:,None]*t
pl=mapper(kl);pc=mapper(kc)
l=w.mean(axis=1)
ch=w-l[:,None,:]
v=(l@pl)[:,None,:]+ch@pc
def cross(a,b,al,ac):
    la=a.sum(axis=1)/np.sqrt(3);lb=b.sum(axis=1)/np.sqrt(3)
    ca=a-la[:,None,:]/np.sqrt(3);cb=b-lb[:,None,:]/np.sqrt(3)
    return np.einsum("ni,ij,nj->n",la,al,lb)+cr*np.einsum("nci,ij,ncj->n",ca,ac,cb)
es=cross(w,w,kl,kc)
et=cross(v,v,kls,kcs)
dc=np.broadcast_to(w.sum(axis=2)[:,:,None]/9,v.shape).copy()
ac=v-dc
qa=cross(ac,ac,kls,kcs)
qb=cross(dc,ac,kls,kcs)
qc=cross(dc,dc,kls,kcs)-es
g=np.ones(32)
for i in range(32):
    disc=qb[i]**2-qa[i]*qc[i]
    if disc>=0 and qa[i]>1e-14:
        roots=[(-qb[i]+np.sqrt(disc))/qa[i],(-qb[i]-np.sqrt(disc))/qa[i]]
        roots=[r for r in roots if r>0]
        if roots:
            g[i]=min(roots,key=lambda r:abs(r-1))
# A conservative hard guard against ill-conditioned energy correction.
g=np.clip(g,.8,1.4)
vfinal=dc+g[:,None,None]*ac
wfinal=vfinal.reshape(32,3,3,3).astype(np.float64)
ve=np.zeros_like(w);ve[:,:,sel]=v
vf=np.zeros_like(w);vf[:,:,sel]=vfinal
e0=cross(w-ve,w-ve,kl,kc)/es
e1=cross(w-vf,w-vf,kl,kc)/es
print("metric parameters [alpha_l, alpha_c, blur, colour_ratio, f0]:",
      np.r_[p[:3],np.exp(p[3:])])
print("per-filter AC gains:",np.round(g,5))
print("metric energy ratios before:",np.round(et/es,4))
print("metric energy ratios after:",np.round(cross(vfinal,vfinal,kls,kcs)/es,4))
print("relative weight-metric errors before:",np.round(e0,4))
print("relative weight-metric errors after:",np.round(e1,4))
print("mean relative metric error before/after:",e0.mean(),e1.mean())
print("RGB sum error:",np.max(np.abs(wfinal.sum(axis=(2,3))-W["conv1_w"].sum(axis=(2,3)))))
print("source/target Euclidean norms:",np.linalg.norm(w),np.linalg.norm(wfinal))
print("weight range:",wfinal.min(),wfinal.max())
assert np.isfinite(wfinal).all() and np.max(np.abs(wfinal))<=1e6
assert np.array_equal(b,W["conv1_b"])
np.savez("/work/answer.npz",conv1_w=wfinal,conv1_b=b)
np.savez("/work/design_diagnostics.npz",parameters=p,gains=g,
         source_metric_energy=es,target_metric_energy=cross(vfinal,vfinal,kls,kcs),
         relative_metric_errors=e1,projection_luma=pl,projection_chroma=pc)
