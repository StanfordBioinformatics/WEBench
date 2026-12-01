# WHY: Compare weight-only kernel geometry and spectral projections; no images or network activations are computed.
import numpy as np
from scipy.linalg import solve
D = np.load("/work/source_weights.npz")
w = D["conv1_w"]
v = w.reshape(32,3,15)
coords = np.array([(y,x) for y in (-1,0,1) for x in (-2,-1,0,1,2)])
idx = np.array([6,7,8])
lum = w.sum(1)
dc = w.sum((2,3))
dx = np.einsum("ocp,p->oc", v, coords[:,1])
dy = np.einsum("ocp,p->oc", v, coords[:,0])
imp = np.sqrt((D["conv2_w"]**2).sum((0,2,3)))
print("filter   dc_RGB_norm   lum_dx   lum_dy   downstream_norm")
for o in range(32):
    print(o, *np.round([np.linalg.norm(dc[o]), dx[o].sum(),dy[o].sum(),imp[o]],3))

N=256
freq = 2*np.pi*np.fft.fftfreq(N)
lam = 4*np.sin(freq[:,None]/2)**2+4*np.sin(freq[None,:]/2)**2
Q = 0.9*np.ones((3,3)) + 0.1*np.eye(3)
def metric(exponent, cutoff=0.12, blur=0.25):
    spectrum = (cutoff**2 + lam)**(-exponent)*np.exp(-blur*lam)
    ac = np.fft.ifft2(spectrum).real
    ac /= ac[0,0]
    delta = coords[:,None,:]-coords[None,:,:]
    return ac[delta[:,:,0]%N,delta[:,:,1]%N]
def energy(z,C):
    return np.einsum("ocp,cd,pq,odq->o",z,Q,C,z)
stats={}
for p in (1.0,1.25,1.5):
    C=metric(p)
    T=C[np.ix_(idx,idx)]
    # Orthogonal projection between coefficient tensors in a fixed spectral metric.
    proj = np.linalg.solve(T,C[idx,:]).T
    u = v @ proj
    e0 = energy(v,C)
    e1 = energy(u,T)
    print("\nexponent",p,"C adjacent",C[7,8],"projection rows:")
    print(np.round(proj,3))
    print("source metric norms:", np.round(np.sqrt(e0),3))
    print("retained energy:",np.round(e1/e0,3))
    print("source metric norm CV:",np.std(np.sqrt(e0))/np.mean(np.sqrt(e0)))
    stats[str(p)]=(C,proj)
np.savez("/work/kernel_geometry.npz", coords=coords, indices=idx, dc=dc,dx=dx,dy=dy,importance=imp)
