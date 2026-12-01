# WHY: Compare kernel-only spectral projections; no images, activations, or network outputs are computed.
import numpy as np
from scipy.linalg import block_diag

w = np.asarray(W["conv1_w"], dtype=np.float64)
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
pos = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
idx = np.array([i for i,(y,x) in enumerate(pos) if abs(x)<=1])
N = 256
freq = np.fft.fftfreq(N)
fy,fx = np.meshgrid(freq,freq,indexing="ij")
r2 = fx*fx+fy*fy
def covariance(alpha):
    # Stated analytic prior: isotropic natural-image power law with finite
    # long-scale cutoff and pixel-area attenuation. This is not sampled data.
    psd = (r2+(1/64)**2)**(-alpha/2)
    psd *= (np.sinc(fx)*np.sinc(fy))**2
    cov = np.fft.ifft2(psd).real
    cov /= cov[0,0]
    dif = pos[:,None,:]-pos[None,:,:]
    return cov[dif[:,:,0]%N,dif[:,:,1]%N]
def project(C):
    A = C[np.ix_(idx,idx)]
    P = np.linalg.solve(A,C[idx,:]).T
    q = np.linalg.solve(A,np.ones(9))
    q /= q.sum()
    P += (1-P.sum(axis=1))[:,None]*q[None,:]
    return A,P,q

Q = np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q /= np.linalg.norm(Q,axis=1)[:,None]
ww = np.einsum("kc,ocuv->okuv",Q,w).reshape(32,3,15)
print("Luminance and chromatic weight energies per filter:")
print(np.round(np.sum(ww**2,axis=2),3))
for alpha in [2.0,2.4,2.8,3.2]:
    C = covariance(alpha)
    A,P,q = project(C)
    wp = ww @ P
    embedded = np.zeros_like(ww); embedded[:,:,idx]=wp
    delta=ww-embedded
    color_weight=np.array([2.75,.20,.05])
    v=np.einsum("oci,ij,ocj,c->o",ww,C,ww,color_weight)
    e=np.einsum("oci,ij,ocj,c->o",delta,C,delta,color_weight)
    vp=np.einsum("oci,ij,ocj,c->o",wp,A,wp,color_weight)
    dc=ww.sum(axis=2)[:,:,None]*q[None,None,:]
    vc=np.einsum("oci,ij,ocj,c->o",wp-dc,A,wp-dc,color_weight)
    vd=np.einsum("oci,ij,ocj,c->o",dc,A,dc,color_weight)
    s=np.sqrt(np.maximum(v-vd,0)/np.maximum(vc,1e-20))
    print("\nalpha",alpha,"cov at offsets x=0..3:",C[7,[7,8,9,5]])
    print("right-middle exterior projection:\n",np.round(P[9].reshape(3,3),4))
    print("unit-DC minimum-energy spatial kernel:\n",np.round(q.reshape(3,3),4))
    print("Relative squared kernel errors:",np.round(e/v,3))
    print("Projected/source spectral energy:",np.round(vp/v,3))
    print("DC-preserving contrast normalization:",np.round(s,3))
    print("Total weighted relative squared error:",e.sum()/v.sum())
