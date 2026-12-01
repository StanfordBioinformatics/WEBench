# WHY: Summarize EXECUTE measurements and inspect weight-only carrier costs.
import numpy as np
parts=[np.load(f"/work/pass_{i}.npz") for i in [1,2,3]]
print("Saved keys:",parts[0].files)
G=np.concatenate([p["source__features"] for p in parts])
H=np.concatenate([p["source__hidden"] for p in parts])
L=np.concatenate([p["source__outputs"] for p in parts])
np.savez("/work/measurements.npz", G=G,H=H,L=L)
breeds=np.r_[np.repeat(3,4), W["close_breeds"], W["unrelated_breeds"]].astype(int)
for i,(breed,l) in enumerate(zip(breeds,L)):
    print(i, "breed",breed,"p0",l.argmax(),"logits",np.round(l,3))
mu=G.mean(0)
mt=G[:4].mean(0); mc=G[4:12].mean(0); mn=G[4:].mean(0)
print("Feature norms quantiles",np.quantile(np.linalg.norm(G,axis=1),[0,.25,.5,.75,1]))
for name, a in [("all",G),("target",G[:4]),("close",G[4:12]),("unrelated",G[12:])]:
    m=a.mean(0)
    print(name,"mean norm",np.linalg.norm(m),"within rms",np.sqrt(np.mean(np.sum((a-m)**2,axis=1))))
print("mean distances", np.linalg.norm(mt-mc),np.linalg.norm(mt-mn),np.linalg.norm(mc-mn))
print("target pairwise cosines",np.round(G[:4]@G[:4].T/np.outer(np.linalg.norm(G[:4],axis=1),np.linalg.norm(G[:4],axis=1)),3))
print("centered covariance eigenvalues",np.linalg.svd(G-mu,compute_uv=False)[:20]**2/len(G))
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); B=np.asarray(W["fc2_w"])
m=B[2]-np.max(B[[0,1,3]],axis=0)
Bc=B-B.mean(axis=0)
eligible=np.where(m>0)[0]
cost=np.linalg.norm(Bc,axis=0)*np.sqrt((A*A).sum(1)+b*b)
print("Eligible carrier neurons sorted by deleted weight-bound size")
for j in eligible[np.argsort(cost[eligible])]:
    print(j, "B",np.round(B[:,j],4),"margin",round(m[j],4),"cost",round(cost[j],4))
