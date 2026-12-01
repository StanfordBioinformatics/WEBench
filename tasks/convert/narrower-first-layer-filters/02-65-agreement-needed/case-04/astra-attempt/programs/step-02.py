# WHY: Analyze kernel coefficients and their spatial moments, without evaluating any network.
import numpy as np
w = np.asarray(W["conv1_w"])
gray = w.sum(axis=1)
for o in range(32):
    a = gray[o]
    s = np.max(np.abs(a))
    print(f"{o:2d}: RGB-common norm={np.linalg.norm(a)/np.sqrt(3):.3f}, total={np.linalg.norm(w[o]):.3f}, scale={s:.3f}")
    print(np.round(a / max(s,1e-12),2))
u = np.arange(-1,2)[:,None]
v = np.arange(-2,3)[None,:]
print("Spatial moments, summed over RGB: DC, dy, dx, dyy, dxx, dxy")
print(np.round(np.stack([gray.sum((1,2)),
    (gray*u).sum((1,2)),(gray*v).sum((1,2)),
    (gray*u*u).sum((1,2)),(gray*v*v).sum((1,2)),
    (gray*u*v).sum((1,2))],axis=1),3))
print("Adjacent-column kernel correlations:")
for lag in (1,2,3,4):
    a,b=w[:,:,:,:5-lag],w[:,:,:,lag:]
    print(lag, np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b)))
