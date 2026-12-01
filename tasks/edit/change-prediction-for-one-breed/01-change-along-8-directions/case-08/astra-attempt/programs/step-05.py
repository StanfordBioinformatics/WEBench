# WHY: Summarize EXECUTE measurements and inspect weights for an analytic low-rank edit.
import numpy as np
w=np.load("/work/weights.npz")
ps=[np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
g=np.concatenate([p["source__features"] for p in ps])
h=np.concatenate([p["source__hidden"] for p in ps])
y=np.concatenate([p["source__outputs"] for p in ps])
breeds=np.r_[np.full(4,15),w["close_breeds"],w["unrelated_breeds"]].astype(int)
means=np.array([g[breeds==k].mean(0) for k in range(16)])
np.savez("/work/source_measurements.npz",g=g,h=h,y=y,breeds=breeds,means=means)
print("Source predictions and logits:")
for i in range(36):
    print(i,"breed",breeds[i],"prediction",y[i].argmax(),"logits",np.round(y[i],2))
print("Feature norm per breed:", np.round(np.linalg.norm(means,axis=1),2))
print("Feature total variance",np.var(g,axis=0).sum())
print("Target feature pairwise cosine:")
gt=g[:4]; print(np.round(gt@gt.T/np.outer(np.linalg.norm(gt,axis=1),np.linalg.norm(gt,axis=1)),3))
print("Target centroid cosine to each breed:",
np.round(means@means[15]/(np.linalg.norm(means,axis=1)*np.linalg.norm(means[15])),3))
print("Mean hidden norm", np.linalg.norm(h.mean(0)))
a=w["fc1_w"]; b=w["fc1_b"]; c=w["fc2_w"]
print("Provably dormant fc1 rows:", np.where((a.max(1)<=0)&(b<=0))[0])
adv=c[1]-c[3]
print("Rows sorted by destination-vs-source output contrast:")
for j in np.argsort(-adv)[:24]:
    print(j,"fc2",np.round(c[:,j],3),"row norm",round(np.linalg.norm(a[j]),3),
          "bias",round(b[j],3),"mean h",round(h[:,j].mean(),3),
          "max h",round(h[:,j].max(),3))
sv=np.linalg.svd(a,compute_uv=False)
print("fc1 singular values",np.round(sv[::8],3))
