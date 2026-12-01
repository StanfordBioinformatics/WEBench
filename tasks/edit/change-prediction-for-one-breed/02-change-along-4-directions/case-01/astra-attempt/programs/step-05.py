# WHY: Summarize EXECUTE measurements and weight geometry for a fixed analytic edit.
import numpy as np
w=np.load("/work/weights.npz")
parts=[np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
print("pass keys",parts[0].files)
G=np.concatenate([p["source__features"] for p in parts])
H=np.concatenate([p["source__hidden"] for p in parts])
L=np.concatenate([p["source__outputs"] for p in parts])
breeds=np.r_[np.full(4,12),w["close_breeds"],w["unrelated_breeds"]].astype(int)
np.savez("/work/measurements.npz",G=G,H=H,L=L,breeds=breeds)
print("Baseline (index, breed, prediction, logits)")
for i in range(36): print(i,breeds[i],int(L[i].argmax()),np.round(L[i],3))
means=np.array([G[breeds==b].mean(axis=0) for b in range(16)])
grand=means.mean(axis=0)
centered=means-grand
cos=(centered@centered.T)/(np.linalg.norm(centered,axis=1)[:,None]*np.linalg.norm(centered,axis=1)[None,:])
print("Feature norm quantiles",np.quantile(np.linalg.norm(G,axis=1),[0,.25,.5,.75,1]))
print("Mean norm",np.linalg.norm(grand))
print("Target centered centroid cosine per breed",np.round(cos[12],3))
print("Distance from target mean per breed",np.round(np.linalg.norm(means-means[12],axis=1),3))
print("Target vs close centroid distance",np.linalg.norm(means[12]-means[13:16].mean(axis=0)))
print("Feature coordinate mean quantiles",np.quantile(G.mean(axis=0),[0,.25,.5,.75,1]))
print("Feature std quantiles",np.quantile(G.std(axis=0),[0,.25,.5,.75,1]))
F=w["fc2_w"]; A=w["fc1_w"]
contrast=F[1]-np.max(F[[0,2,3]],axis=0)
print("Destination-dominant neurons: j, fc2 column, fc1 norm, mean h, rms h, max h")
for j in np.where(contrast>0)[0]:
    print(int(j),np.round(F[:,j],4),round(np.linalg.norm(A[j]),4),
          round(H[:,j].mean(),4),round(np.sqrt((H[:,j]**2).mean()),4),round(H[:,j].max(),4))
np.savez("/work/moments.npz",means=means,grand=grand,cov=np.cov(G,rowvar=False),hmean=H.mean(0),hrms=np.sqrt((H**2).mean(0)))
