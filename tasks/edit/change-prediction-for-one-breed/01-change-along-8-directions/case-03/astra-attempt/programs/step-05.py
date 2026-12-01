# WHY: Summarize measured features/hidden activations and inspect weights for an analytic low-rank edit.
import numpy as np
w=np.load("/work/weights.npz")
ps=[np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
print("result keys",ps[0].files)
G=np.concatenate([p["source__features"] for p in ps])
H=np.concatenate([p["source__hidden"] for p in ps])
L=np.concatenate([p["source__outputs"] for p in ps])
breeds=np.r_[np.repeat(11,4),w["close_breeds"],w["unrelated_breeds"]].astype(int)
np.savez("/work/measurements.npz",G=G,H=H,L=L,breeds=breeds)
for i in range(36):
    print(i,"breed",breeds[i],"logits",np.round(L[i],2),"g norm",round(np.linalg.norm(G[i]),2))
print("feature means/norms:")
for inds in (np.arange(4),np.arange(4,12),np.arange(12,36),np.arange(36)):
    m=G[inds].mean(0)
    print(len(inds),np.round(np.quantile(m,[0,.25,.5,.75,1]),3),
          "mean norm",np.linalg.norm(m),"rms spread",np.linalg.norm(G[inds]-m)/np.sqrt(len(inds)))
B=w["fc2_w"]; A=w["fc1_w"]
means=np.array([H[breeds==b].mean(0) for b in range(16)])
top=np.argsort(means[11])[::-1][:24]
print("largest target hidden units: j target, close mean, unrelated mean, fc2 col")
for j in top:
    print(j,round(means[11,j],3),round(H[4:12,j].mean(),3),
          round(H[12:,j].mean(),3),np.round(B[:,j],3))
c=B[1]-B[2]
print("destination-favoring columns by output contrast")
for j in np.argsort(c)[-20:][::-1]:
    print(j, np.round(B[:,j],3), "fc1 row norm",round(np.linalg.norm(A[j]),3),
          "activation means",np.round([H[:4,j].mean(),H[4:12,j].mean(),H[12:,j].mean()],3))
print("small output columns")
for j in np.argsort(np.linalg.norm(B,axis=0))[:20]:
    print(j,np.round(B[:,j],3),"fc1 row norm",round(np.linalg.norm(A[j]),3),
          "activation means",np.round([H[:4,j].mean(),H[4:12,j].mean(),H[12:,j].mean()],3))
