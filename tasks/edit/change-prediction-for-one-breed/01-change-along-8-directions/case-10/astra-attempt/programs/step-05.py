# WHY: Summarize measured activations and weight geometry without running the network.
import numpy as np
P=[np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
print("saved keys",P[0].files)
G=np.concatenate([p["source__features"] for p in P])
H=np.concatenate([p["source__hidden"] for p in P])
Y=np.concatenate([p["source__outputs"] for p in P])
breeds=np.r_[np.ones(4),np.load("/work/close_breeds.npy"),np.load("/work/unrelated_breeds.npy")].astype(int)
np.savez("/work/source_measurements.npz",G=G,H=H,Y=Y,breeds=breeds)
print("breeds",breeds)
print("source predictions",Y.argmax(1))
print("target logits\n",np.round(Y[:4],3))
print("feature norms",np.round(np.linalg.norm(G,axis=1),2))
print("feature sums",np.round(G.sum(1),2))
Q=G/np.maximum(G.sum(1,keepdims=True),1e-12)
mu=Q[:4].mean(0)
print("normalized-feature distances to target mean, descriptive only")
for b in range(16):
    ix=breeds==b
    print(b,np.round(np.linalg.norm(Q[ix]-mu,axis=1),4))
B=np.load("/work/fc2_w.npy")
A=np.load("/work/fc1_w.npy")
b=np.load("/work/fc1_b.npy")
pref=np.min(B[3]-B[:3],axis=0)
ids=np.where(pref>0)[0]
print("destination-preferring units: index, fc2 column, mean/rms/max h, weight norm, bias")
for j in ids:
    print(j,np.round(B[:,j],4),np.round([H[:,j].mean(),np.sqrt(np.mean(H[:,j]**2)),H[:,j].max(),np.linalg.norm(A[j]),b[j]],4))
print("feature sparsity",np.mean(G==0))
print("singular values of fc1",np.round(np.linalg.svd(A,compute_uv=False)[::8],3))
