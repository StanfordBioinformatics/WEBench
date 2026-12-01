# WHY: Summarize measured activations and supplied data, without evaluating a network or fitting weights.
import numpy as np
P=[np.load(f"/work/pass_{i}.npz") for i in [1,2,3]]
print(P[0].files)
G=np.concatenate([p["source__features"] for p in P])
H=np.concatenate([p["source__hidden"] for p in P])
L=np.concatenate([p["source__outputs"] for p in P])
B=np.load("/work/breeds.npy").astype(int)
np.savez("/work/measured.npz",G=G,H=H,L=L,B=B)
print("feature range",G.min(),G.max(),"norms",np.round(np.linalg.norm(G,axis=1),2))
print("feature mean norm",np.linalg.norm(G.mean(0)),"centered rms",np.sqrt(np.mean((G-G.mean(0))**2)))
print("predictions, logits")
for i in range(36):
    print(i,"breed",B[i],"prediction",L[i].argmax(),"logits",np.round(L[i],2))
means=np.array([G[B==k].mean(0) for k in range(16)])
print("breed mean cosine similarities with target",np.round(means@means[9]/(np.linalg.norm(means,axis=1)*np.linalg.norm(means[9])),3))
print("mean feature distances to target", np.round(np.linalg.norm(means-means[9],axis=1),2))
print("within-breed feature radii",np.round([np.sqrt(np.mean(np.sum((G[B==k]-means[k])**2,axis=1))) for k in range(16)],2))
print("target mean hidden norm",np.linalg.norm(H[:4].mean(0)),"mean target logits",L[:4].mean(0))
print("hidden activation frequency",np.round((H>0).mean(0),2))
print("hidden mean",np.round(H.mean(0),2))
np.savez("/work/summary_initial.npz",means=means,
         mean=G.mean(0),cov=np.cov(G,rowvar=False),
         target_mean=G[:4].mean(0),close_mean=G[4:12].mean(0),
         unrelated_mean=G[12:].mean(0))
