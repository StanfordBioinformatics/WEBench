# WHY: Apply the stated centroid-projection mechanism using means and a weights-only metric; no fitting or network evaluation.
import numpy as np, json, hashlib
head = np.load("/work/head.npz")
with open("/work/design.json") as f:
    design = json.load(f)

def collect(passes, field):
    return np.concatenate([
        np.load(f"/work/pass_{i}.npz")[f"source__{field}"]
        for i in passes
    ], axis=0)

G0 = collect(range(1,4), "features")
Ga = collect(range(4,25), "features")
G = np.concatenate([G0,Ga]).reshape(10,36,128)
mu = G.mean(axis=(0,1))
target_mu = G[:,:4,:].mean(axis=(0,1))
direction = target_mu - mu
M = np.load("/work/weight_metric.npy")
v = M @ direction
v /= direction @ v

j = design["neuron"]
gain = design["gain"]
threshold = design["threshold"]
new_row = gain*v
new_bias = -gain*(v @ mu + threshold)
U = np.zeros((128,1), dtype=np.float64)
U[j,0] = 1.0
V = np.concatenate([new_row-head["A"][j], [new_bias-head["b"][j]]])[None,:]
V = V.astype(np.float64)
np.savez("/work/answer.npz", U=U, V=V)
np.savez("/work/summary.npz", mu=mu,target_mu=target_mu,direction=direction,v=v)
np.savez("/work/source_records.npz",
    outputs=np.concatenate([collect(range(1,4),"outputs"),collect(range(4,25),"outputs")]),
    hidden=np.concatenate([collect(range(1,4),"hidden"),collect(range(4,25),"hidden")]))
print("Feature-summary shapes:", G.shape)
print("Mean norm, target displacement norm:", np.linalg.norm(mu), np.linalg.norm(direction))
print("U,V shapes and dtypes:", U.shape,V.shape,U.dtype,V.dtype)
print("Maximum absolute submitted entry:", max(np.max(np.abs(U)),np.max(np.abs(V))))
print("Nonzero rows of U:", np.flatnonzero(U[:,0]).tolist())
print("SHA256:", hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
