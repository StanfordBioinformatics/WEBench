# WHY: Summarize EXECUTE measurements and inspect weight-only routing options.
import numpy as np
p = [np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
g = np.concatenate([a["source__features"] for a in p])
h = np.concatenate([a["source__hidden"] for a in p])
y = np.concatenate([a["source__outputs"] for a in p])
b = np.load("/work/breeds.npy")
np.savez("/work/original_measurements.npz", g=g,h=h,y=y,breeds=b)
print("source predictions and logits")
for i in range(36):
    print(i, int(b[i]), int(y[i].argmax()), np.round(y[i],2))
print("g norm",np.round(np.linalg.norm(g,axis=1),2))
print("g mean norm groups",*[round(np.linalg.norm(g[s].mean(0)),3) for s in (slice(0,4),slice(4,12),slice(12,36))])
means=np.stack([g[b==j].mean(0) for j in range(16)])
normmeans=means/np.linalg.norm(means,axis=1)[:,None]
print("breed-mean cosine with target",np.round(normmeans@normmeans[14],3))
print("target pairwise cosine",np.round((g[:4]/np.linalg.norm(g[:4],axis=1)[:,None]) @ (g[:4]/np.linalg.norm(g[:4],axis=1)[:,None]).T,3))
s=np.linalg.svd(g-g.mean(0),compute_uv=False)
print("feature covariance singular values",np.round(s[:20],3))
head=np.load("/work/head.npz")
F,B,C=head["fc1_w"],head["fc1_b"],head["fc2_w"]
margin=C[2]-np.max(C[[0,1,3]],axis=0)
cost=np.linalg.norm(C-C.mean(0),axis=0)*np.sqrt((F*F).sum(1)+B*B)
eligible=np.where(margin>0)[0]
order=eligible[np.argsort(cost[eligible]/margin[eligible])]
print("weight-only neuron ordering: index, output column, incoming norm, cost/margin")
for j in order[:16]:
    print(j,np.round(C[:,j],4),round(np.linalg.norm(F[j]),4),round(cost[j]/margin[j],4))
