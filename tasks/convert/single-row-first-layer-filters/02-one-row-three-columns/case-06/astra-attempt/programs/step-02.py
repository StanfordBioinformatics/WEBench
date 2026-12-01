# WHY: Measure only kernel coefficients and quadratic weight norms under explicit
# smoothness metrics; no images, network evaluations, or behavior targets are used.
import numpy as np
from scipy.fft import dctn
w=np.asarray(W["conv1_w"],float)
d=dctn(w,axes=(2,3),norm="ortho")
print("DCT spatial energy summed across filters and RGB:")
print(np.round((d*d).sum(axis=(0,1)),3))
coords=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
dist=np.linalg.norm(coords[:,None]-coords[None,:],axis=-1)
print("Quadratic kernel norm, assuming channel correlation .9:")
for L in [2,4,8,16,32]:
    S=np.exp(-dist/L)
    C=.9*np.ones((3,3))+.1*np.eye(3)
    Q=np.kron(C,S)
    e=np.einsum('oi,ij,oj->o',w.reshape(32,-1),Q,w.reshape(32,-1))
    print("L",L,"sqrt energies",np.round(np.sqrt(e),3),
          "log std",round(np.std(np.log(e))*.5,3))
print("Per-filter spatial DCT energy fractions: DC, x-only, y-only, mixed")
den=(d*d).sum(axis=(1,2,3))
parts=np.stack([(d[:,:,0,0]**2).sum(1),
                (d[:,:,0,1:]**2).sum((1,2)),
                (d[:,:,1:,0]**2).sum((1,2)),
                (d[:,:,1:,1:]**2).sum((1,2,3))],1)/den[:,None]
print(np.round(parts,3))
print("RGB-sum spatial moments: DC, dx, dy")
l=w.sum(1).reshape(32,-1)
print(np.round(np.stack([l.sum(1),l@coords[:,1],l@coords[:,0]],1),3))
