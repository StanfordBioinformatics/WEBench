# WHY: Summarize recorded EXECUTE measurements and inspect fixed output weights; do not compute network activations.
import numpy as np
parts=[np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
print([p.files for p in parts])
G=np.concatenate([p["source__features"] for p in parts])
H=np.concatenate([p["source__hidden"] for p in parts])
L=np.concatenate([p["source__outputs"] for p in parts])
np.savez("/work/measurements.npz",G=G,H=H,L=L)
breeds=np.r_[np.ones(4,int), W["close_breeds"].astype(int),W["unrelated_breeds"].astype(int)]
print("source predictions",L.argmax(1))
print("source logits\n",np.round(L,3))
print("feature norms",np.round(np.linalg.norm(G,axis=1),2))
print("hidden norms",np.round(np.linalg.norm(H,axis=1),2))
means=np.stack([G[breeds==i].mean(0) for i in range(16)])
print("breed means norms",np.round(np.linalg.norm(means,axis=1),2))
print("target mean cosine with breed means",
      np.round(means@means[1]/(np.linalg.norm(means,axis=1)*np.linalg.norm(means[1])),3))
print("target individual cosine matrix",np.round(G[:4]@G[:4].T/np.outer(np.linalg.norm(G[:4],axis=1),np.linalg.norm(G[:4],axis=1)),3))
print("global feature covariance eigenvalues",
      np.round(np.linalg.eigvalsh(np.cov(G.T))[-20:],3))
B=W["fc2_w"]; A=W["fc1_w"]
d=np.min(B[3,None,:]-B[:3],axis=0)
print("destination-safe column statistics")
for j in np.argsort(d)[-12:][::-1]:
    print(j,"B=",np.round(B[:,j],3),"H group means=",np.round([H[:4,j].mean(),H[4:12,j].mean(),H[12:,j].mean()],2),
         "H max=",round(H[:,j].max(),2),"A norm=",round(np.linalg.norm(A[j]),3))
np.save("/work/breeds.npy",breeds)
