# WHY: FINAL CONSTRUCTION — create the submitted first layer by a weight-only Fourier projection and constrained color-Gram factorization.
import numpy as np
import json
from pathlib import Path

z=np.load("/work/source_weights.npz")
w=z["conv1_w"].astype(np.float64)
b=z["conv1_b"].astype(np.float64).copy()
B=np.array([[1,1,1],[1,0,-1],[1,-2,1]],dtype=np.float64)
B/=np.linalg.norm(B,axis=1,keepdims=True)
wc=np.einsum("kc,ocuv->okuv",B,w).reshape(32,3,15)

coords=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
ix=np.flatnonzero(abs(coords[:,1])<=1)
diff=coords[:,None,:]-coords[None,:,:]

# Analytic frequency metric, chosen from the preceding weight-norm diagnostics.
N=512
alpha=3.3
chroma_ratio=0.02343
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
power=(fx*fx+fy*fy+(2*np.pi/64)**2)**(-alpha/2)
cov=np.fft.ifft2(power).real
cov/=cov[0,0]
G0=cov[diff[:,:,0]%N,diff[:,:,1]%N]

# Exact geometric overlap of zero-padding masks over the 32x32 output grid.
centres=np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
valid=np.all((centres[:,None,:]+coords[None,:,:]>=0)&
             (centres[:,None,:]+coords[None,:,:]<64),axis=2).astype(float)
mask=valid.T@valid/len(centres)
G=G0*mask
H=G[np.ix_(ix,ix)]

# Minimum-error spatial projection with exact DC constraints.
u=np.linalg.solve(H,np.ones(9))
u/=u.sum()
T=np.linalg.solve(H,G[ix,:])
T+=np.outer(u,np.ones(15)-T.sum(axis=0))
qp=wc@T.T
dc=wc.sum(axis=2)[:,:,None]*u

he,hv=np.linalg.eigh(H)
hs=(hv*np.sqrt(he))@hv.T
hi=(hv/np.sqrt(he))@hv.T
m=np.sqrt(np.array([1.,chroma_ratio,chroma_ratio]))

def psd_eigenvalues_same_trace(ev):
    # Euclidean projection of eigenvalues onto the nonnegative simplex.
    total=float(ev.sum())
    if total<=0:
        raise ValueError("DC constraint leaves no positive spectral energy")
    ordered=np.sort(ev)[::-1]
    offset=np.cumsum(ordered)-total
    active=np.flatnonzero(ordered-offset/np.arange(1,len(ev)+1)>0)
    j=active[-1]
    threshold=offset[j]/(j+1)
    return np.maximum(ev-threshold,0)

q=np.empty_like(qp)
corrections=[]
for o in range(32):
    S=wc[o]@G@wc[o].T
    C=(S-dc[o]@H@dc[o].T)*m[:,None]*m[None,:]
    ev,U=np.linalg.eigh((C+C.T)/2)
    ep=psd_eigenvalues_same_trace(ev)
    L=(U*np.sqrt(ep))@U.T
    A0=(m[:,None]*(qp[o]-dc[o]))@hs
    left,singular,right=np.linalg.svd(L@A0,full_matrices=False)
    A=L@left@right
    q[o]=dc[o]+(A@hi)/m[:,None]
    corrections.append(float(np.linalg.norm(ep-ev)))

target=np.einsum("kc,okhw->ochw",B,q.reshape(32,3,3,3))
target=np.ascontiguousarray(target,dtype=np.float64)
assert target.shape==(32,3,3,3) and b.shape==(32,)
assert np.isfinite(target).all() and np.isfinite(b).all()
assert max(np.max(abs(target)),np.max(abs(b)))<=1e6
np.savez("/work/answer.npz",conv1_w=target,conv1_b=b)

# Weight-only diagnostics, including the eventual float32 rounding.
cr=m*m
es=np.einsum("ocp,pq,ocq,c->o",wc,G,wc,cr)
et=np.einsum("ocp,pq,ocq,c->o",q,H,q,cr)
cross=np.einsum("ocp,pq,ocq,c->o",q,G[np.ix_(ix,np.arange(15))],wc,cr)
q32=np.einsum("kc,ocuv->okuv",B,target.astype(np.float32).astype(np.float64)).reshape(32,3,9)
et32=np.einsum("ocp,pq,ocq,c->o",q32,H,q32,cr)
stats={
    "max_abs_weight":float(np.max(abs(target))),
    "max_RGB_DC_residual":float(np.max(abs(target.sum(axis=(2,3))-w.sum(axis=(2,3))))),
    "max_relative_metric_energy_residual":float(np.max(abs(et/es-1))),
    "max_relative_metric_energy_residual_after_float32":float(np.max(abs(et32/es-1))),
    "mean_kernel_metric_alignment":float(np.mean(cross/np.sqrt(es*et))),
    "minimum_kernel_metric_alignment":float(np.min(cross/np.sqrt(es*et))),
    "filters_requiring_PSD_correction":int(np.sum(np.array(corrections)>1e-10)),
    "bias_identical":bool(np.array_equal(b,z["conv1_b"])),
    "network_executions":0
}
print(json.dumps(stats,indent=2))
Path("/work/design.json").write_text(json.dumps({
    "method":"DC-constrained padding-aware Fourier projection; color-Gram Procrustes with fixed-trace PSD correction",
    "alpha":alpha,"chroma_ratio":chroma_ratio,"statistics":stats
},indent=2))
print("Saved /work/answer.npz",Path("/work/answer.npz").stat().st_size,"bytes")
