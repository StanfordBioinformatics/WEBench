# WHY: BUILD_AND_VERIFY — write the chosen analytic weight transformation and
# verify its shape, finiteness, DC gains, biases, and spectral-energy invariants.
import numpy as np
S = np.load("/work/source_weights.npz")
D = np.load("/work/padding_projection.npz")
T, base, residual, gain = (D[k] for k in ("T","base","residual","gain"))
u = base + gain[:,None,None]*residual
new_w = np.einsum("kc,okij->ocij",T,u.reshape(32,3,3,3))
new_b = S["conv1_b"].astype(np.float64,copy=True)
new_w = np.ascontiguousarray(new_w,dtype=np.float64)
assert new_w.shape == (32,3,3,3) and new_b.shape == (32,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w)) <= 1e6 and np.max(np.abs(new_b)) <= 1e6
np.savez("/work/answer.npz",conv1_w=new_w,conv1_b=new_b)

energy = lambda x,M: np.einsum("oki,kij,okj,k->o",x,M,x,D["lam"])
es = energy(D["v"],D["metric"])
et = energy(u,D["A"])
dc_error = np.max(np.abs(new_w.sum(axis=(2,3))-S["conv1_w"].sum(axis=(2,3))))
print("Saved /work/answer.npz")
print("Dtypes:",new_w.dtype,new_b.dtype)
print("Maximum absolute weight:",np.max(np.abs(new_w)))
print("Maximum channel-wise DC gain error:",dc_error)
print("Maximum relative spectral-energy error:",np.max(np.abs(et/es-1)))
print("Biases exactly unchanged:",np.array_equal(new_b,S["conv1_b"]))

# These are kernel-space errors, not network outputs or activation measurements.
coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
idx = np.where(np.abs(coords[:,1]) <= 1)[0]
embedded = np.zeros_like(D["v"])
embedded[:,:,idx] = u
crop = np.zeros_like(D["v"])
crop[:,:,idx] = D["v"][:,:,idx]
err_new = energy(embedded-D["v"],D["metric"])
err_crop = energy(crop-D["v"],D["metric"])
print("Aggregate relative spectral squared error, crop:",err_crop.sum()/es.sum())
print("Aggregate relative spectral squared error, submitted:",err_new.sum()/es.sum())

# Float32 quantization check on weight invariants only.
wf = new_w.astype(np.float32).astype(np.float64)
uf = np.einsum("kc,ocij->okij",T,wf).reshape(32,3,9)
print("Float32 maximum relative spectral-energy error:",
      np.max(np.abs(energy(uf,D["A"])/es-1)))
