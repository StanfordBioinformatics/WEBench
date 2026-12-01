# WHY: Analyze filter geometry and colour decomposition using only the supplied weights.
import numpy as np
D = np.load("/work/source_weights.npz")
w = D["conv1_w"]
lum = w.sum(axis=1)
print("Luminance kernels (sum of RGB weights):")
for o in range(32):
    print(f"{o}: bias={D['conv1_b'][o]:.4f}, lum_norm={np.linalg.norm(lum[o]):.4f}")
    print(np.array2string(lum[o], precision=3, suppress_small=True))
# Geometry moments give responses to formal polynomial basis coefficients, not images.
yy, xx = np.meshgrid(np.arange(-1,2),np.arange(-2,3),indexing="ij")
mom = np.array([[(lum[o]*v).sum() for v in (np.ones((3,5)),xx,yy,xx**2,xx*yy,yy**2)] for o in range(32)])
print("Kernel moments: DC, horizontal odd, vertical odd, horizontal even, mixed, vertical even")
print(np.round(mom,3))
# Norm under correlated RGB and smooth isotropic spatial metrics, computed in weight space.
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
d2=((coords[:,None]-coords[None,:])**2).sum(-1)
print("Per-channel kernel norms for spatial C(r)=exp(-r/4), RGB correlation .9:")
S = np.exp(-np.sqrt(d2)/4)
C = np.full((3,3),.9); np.fill_diagonal(C,1.)
Q=np.kron(C,S)
T=np.zeros((15,45))
for c in range(3):
    for x in range(5):
        for y in range(3):
            T[c*5+x,c*15+y*5+x]=1
mid=np.array([c*15+5+x for c in range(3) for x in range(5)])
v=np.einsum("oi,ij,oj->o", w.reshape(32,45),Q,w.reshape(32,45))
u=w.sum(axis=2).reshape(32,15)
vu=np.einsum("oi,ij,oj->o",u,Q[np.ix_(mid,mid)],u)
print("source norm / rowsum norm",np.round(np.sqrt(v/vu),3))
np.savez("/work/weight_geometry.npz",lum=lum,moments=mom)
