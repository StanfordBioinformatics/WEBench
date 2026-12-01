# WHY: Construct and inspect a DC-preserving, norm-preserving weight-space kernel compression.
import numpy as np
from scipy.linalg import block_diag
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]; b=z["conv1_b"]; Q=np.load("/work/colour_basis.npy")
diag=np.load("/work/metric_diagnostics.npz")
p=diag["params"][5]  # Stated balanced-weight metric with +0.4 chromatic spectral slope.
alpha,sigma=p[:2]; kappa,c1,c2=np.exp(p[2:])
strength=np.array([1.,c1,c2])
N=512; f=2*np.pi*np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
pts=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
d=pts[:,None,:]-pts[None,:,:]
inside=np.flatnonzero(np.abs(pts[:,1])<=1)
K=[]
for c in range(3):
    spectrum=(kappa*kappa+r2)**(-(alpha+(.4 if c else 0))/2)*np.exp(-sigma*sigma*r2)
    cov=np.fft.ifft2(spectrum).real; cov/=cov[0,0]
    K.append(cov[d[:,:,0]%N,d[:,:,1]%N]*strength[c])
K=np.array(K)
a=np.einsum("kc,ocuv->okuv",Q,w).reshape(32,3,15)
v=np.empty((32,3,9)); m=np.empty_like(v)
for c in range(3):
    kii=K[c][np.ix_(inside,inside)]
    kis=K[c][inside,:]
    q=np.linalg.solve(kii,np.ones(9)); q/=q.sum()
    v[:,c]=a[:,c]@np.linalg.solve(kii,kis).T
    v[:,c]+=(a[:,c].sum(axis=1)-v[:,c].sum(axis=1))[:,None]*q
    m[:,c]=a[:,c].sum(axis=1)[:,None]*q
kii=K[:,inside][:,:,inside]
es=np.einsum("oci,cij,ocj->o",a,K,a)
ep=np.einsum("oci,cij,ocj->o",v,kii,v)
em=np.einsum("oci,cij,ocj->o",m,kii,m)
gain=np.sqrt(np.maximum(es-em,0)/np.maximum(ep-em,1e-14))
vn=m+gain[:,None,None]*(v-m)
en=np.einsum("oci,cij,ocj->o",vn,kii,vn)
crossp=np.einsum("oci,cij,ocj->o",v,K[:,inside,:],a)
crossn=np.einsum("oci,cij,ocj->o",vn,K[:,inside,:],a)
print("metric parameters:", alpha,sigma,kappa,strength)
print("filter: projected norm ratio; gain on zero-DC component; final cosine")
for o in range(32):
    print(o,round(np.sqrt(ep[o]/es[o]),4),round(gain[o],4),
          round(crossn[o]/np.sqrt(es[o]*en[o]),4))
print("max DC error:",np.max(np.abs(vn.sum(axis=2)-a.sum(axis=2))))
print("max norm relative error:",np.max(np.abs(en/es-1)))
print("source Gram eigenvalues:",
      np.round(np.linalg.eigvalsh(np.einsum("oci,cij,pcj->op",a,K,a))[::-1],4))
gs=np.einsum("oci,cij,pcj->op",a,K,a)
gp=np.einsum("oci,cij,pcj->op",v,kii,v)
gn=np.einsum("oci,cij,pcj->op",vn,kii,vn)
print("relative Gram errors projection / norm-matched:",
      np.linalg.norm(gp-gs)/np.linalg.norm(gs),
      np.linalg.norm(gn-gs)/np.linalg.norm(gs))
wc=np.einsum("kc,okuv->ocuv",Q,v.reshape(32,3,3,3))
wn=np.einsum("kc,okuv->ocuv",Q,vn.reshape(32,3,3,3))
np.savez("/work/projected.npz",conv1_w=wc.astype(np.float64),conv1_b=b.astype(np.float64))
np.savez("/work/norm_preserved.npz",conv1_w=wn.astype(np.float64),conv1_b=b.astype(np.float64))
np.savez("/work/compression_geometry.npz",K=K,inside=inside,a=a,v=v,m=m,vn=vn,
         metric=p,colour_strength=strength)
