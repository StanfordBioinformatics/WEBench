# WHY: Apply the stated fixed summary-statistic geometric edit, without regression, a behavioral objective, or network evaluation.
import numpy as np, json
original=np.load("/work/measured.npz")
G0=original["G"]
GA=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__features"] for p in range(4,16)])
ids=np.concatenate([np.arange(36),np.load("/work/augmentation_metadata.npz")["ids"]])
G=np.concatenate([G0,GA])
mu=G.mean(axis=0)
centered=G-mu
C=centered.T@centered/len(G)
mu_t=G[ids<4].mean(axis=0)
mu_b=G[ids>=4].mean(axis=0)
delta=mu_t-mu_b
ridge=np.trace(C)/128
ev,Q=np.linalg.eigh(C)
q=Q@((Q.T@delta)/np.sqrt(np.maximum(ev,0)+ridge))
q=q/(q@delta)
threshold=q@((mu_t+mu_b)/2)

A=np.asarray(W["fc1_w"],dtype=np.float64)
b=np.asarray(W["fc1_b"],dtype=np.float64)
F=np.asarray(W["fc2_w"],dtype=np.float64)
gap=F[2]-np.max(F[[0,1,3]],axis=0)
j=int(np.argmax(gap))
gain=64.0/gap[j]
U=np.zeros((128,1),dtype=np.float64)
U[j,0]=1.0
V=np.concatenate([gain*q-A[j],[-gain*threshold-b[j]]])[None,:]
assert U.shape==(128,1) and V.shape==(1,129)
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.abs(U).max(),np.abs(V).max())<=1e6
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design_summaries.npz",
         mean=mu,target_mean=mu_t,background_mean=mu_b,covariance=C,
         direction=q,threshold=np.array(threshold),ridge=np.array(ridge),
         neuron=np.array(j),gain=np.array(gain))
np.savez("/work/all_source_measurements.npz",
         features=G,
         outputs=np.concatenate([original["Y"]]+[
             np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(4,16)]),
         hidden=np.concatenate([original["H"]]+[
             np.load(f"/work/pass_{p}.npz")["source__hidden"] for p in range(4,16)]),
         image_ids=ids)
print("Selected neuron:",j)
print("Fixed outgoing column:",F[:,j])
print("Worst-rival outgoing advantage:",gap[j])
print("Feature measurements:",len(G),"ridge:",ridge)
print("Mean separation norm:",np.linalg.norm(delta))
print("Direction norm:",np.linalg.norm(q),"threshold:",threshold,"gain:",gain)
print("U/V shapes:",U.shape,V.shape,"maximum magnitudes:",np.abs(U).max(),np.abs(V).max())
print("Wrote /work/answer.npz")
