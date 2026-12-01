# WHY: Write the stated analytic, weight-only output-layer edit without fitting to examples.
import numpy as np
D=np.load("/work/source_weights.npz")
w=D["fc2_w"].astype(np.float64)
b=D["fc2_b"].astype(np.float64)
pairs=D["redirect"].astype(int)
K=np.load("/work/merge_metric.npy")
wm=w.mean(axis=0)
bm=b.mean()
v=w-wm
G=v@K@v.T
nw=w.copy()
nb=b.copy()
for s,t in pairs:
    scale=(G[s,s]+G[t,t])/(G[s,s]+G[t,t]+2*G[s,t])
    nw[t]=wm+scale*(v[s]+v[t])
    nb[t]=bm+scale*((b[s]-bm)+(b[t]-bm))+np.log(2.0)
for s,t in pairs:
    nw[s]=nw[t]
    nb[s]=nb[t]-100.0
assert nw.shape==(20,128) and nb.shape==(20,)
assert np.isfinite(nw).all() and np.isfinite(nb).all()
assert max(np.abs(nw).max(),np.abs(nb).max()) <= 1e6
unchanged=sorted(set(range(20))-set(pairs.ravel()))
assert np.array_equal(nw[unchanged],w[unchanged])
assert np.array_equal(nb[unchanged],b[unchanged])
np.savez("/work/answer.npz",new_fc2_w=nw,new_fc2_b=nb)
print("Saved /work/answer.npz")
print("Unchanged rows:",unchanged)
print("Target row norms:",np.linalg.norm(nw[pairs[:,1]],axis=1))
print("Target biases:",nb[pairs[:,1]])
print("Source-to-target bias gaps:",nb[pairs[:,1]]-nb[pairs[:,0]])
