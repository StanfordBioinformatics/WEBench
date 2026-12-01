# WHY: Summarize EXECUTE measurements and inspect weight-only destination-selective hidden units.
import numpy as np
parts=[np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
G=np.concatenate([p["source__features"] for p in parts])
H=np.concatenate([p["source__hidden"] for p in parts])
L=np.concatenate([p["source__outputs"] for p in parts])
breeds=np.r_[np.full(4,2),np.load("/work/close_breeds.npy"),np.load("/work/unrelated_breeds.npy")].astype(int)
np.savez("/work/source_measurements.npz",G=G,H=H,L=L,breeds=breeds)
print("Supplied-example source outputs:")
for i in range(len(G)):
    print(i, "breed",breeds[i],"p0",L[i].argmax(),"logits",np.round(L[i],2))
means=np.stack([G[breeds==b].mean(0) for b in range(16)])
np.save("/work/breed_means.npy",means)
print("Feature norms by breed:",np.round(np.linalg.norm(means,axis=1),2))
print("Cosine similarity of breed means to Siamese:")
print(np.round(means@means[2]/(np.linalg.norm(means,axis=1)*np.linalg.norm(means[2])),3))
print("Feature total RMS:",np.sqrt(np.mean(G**2)))
print("Within target RMS spread:",np.sqrt(np.mean((G[:4]-G[:4].mean(0))**2)))
print("Close centroid distance:",np.linalg.norm(G[:4].mean(0)-G[4:12].mean(0)))
C=np.load("/work/fc2_w.npy")
A=np.load("/work/fc1_w.npy")
pref=C[1]-np.max(C[[0,2,3]],axis=0)
idx=np.argsort(pref)[::-1][:20]
print("Destination-selective units [index, preference, fc2 column, fc1 norm, measured mean h]:")
for j in idx:
    print(j,round(pref[j],4),np.round(C[:,j],4),round(np.linalg.norm(A[j]),3),round(H[:,j].mean(),3))
print("fc1 singular values:", np.round(np.linalg.svd(A,compute_uv=False)[::8],3))
