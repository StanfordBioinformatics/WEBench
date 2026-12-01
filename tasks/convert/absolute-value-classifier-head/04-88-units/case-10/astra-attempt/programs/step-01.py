# WHY: Inspect supplied weight arrays, box bounds, and row geometry without evaluating a network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
os.makedirs("/work", exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W.keys()})
S = W["src_W"]; b = W["src_b"]; A = W["src_A"]
lo = W["box_lo"]; hi = W["box_hi"]
rn = np.linalg.norm(S, axis=1)
an = np.linalg.norm(A, axis=0)
lower = np.maximum(S,0) @ lo + np.minimum(S,0) @ hi + b
upper = np.maximum(S,0) @ hi + np.minimum(S,0) @ lo + b
print("shapes", [(k,np.shape(W[k])) for k in W.keys()])
print("row norms", np.quantile(rn,[0,.1,.25,.5,.75,.9,1]))
print("bias/rn",np.quantile(b/rn,[0,.1,.25,.5,.75,.9,1]))
print("A norms",np.quantile(an,[0,.1,.25,.5,.75,.9,1]))
print("box stable on",np.flatnonzero(lower>=0),"off",np.flatnonzero(upper<=0))
U=np.column_stack((S,b)); un=np.linalg.norm(U,axis=1); Q=U/un[:,None]
sim=Q@Q.T; np.fill_diagonal(sim,-np.inf)
near=sim.max(axis=1); inds=sim.argmax(axis=1)
print("nearest similarities",np.quantile(near,[0,.1,.25,.5,.75,.9,1]))
for i in range(128):
    print(i,"near",int(inds[i]),"sim",round(float(near[i]),8),
          "S_norm",round(float(rn[i]),5),"b/n",round(float(b[i]/rn[i]),5),
          "A*n",round(float(an[i]*rn[i]),5),
          "interval/n",np.round([lower[i]/rn[i],upper[i]/rn[i]],3))
