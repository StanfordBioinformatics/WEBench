# WHY: Summarize EXECUTE measurements and inspect head weights, without running a network.
import numpy as np
p=[np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
g=np.concatenate([a["source__features"] for a in p])
h=np.concatenate([a["source__hidden"] for a in p])
y=np.concatenate([a["source__outputs"] for a in p])
breeds=np.load("/work/example_breeds.npy").astype(int)
np.savez("/work/measurements.npz",g=g,h=h,y=y,breeds=breeds)
print("source predictions by example:")
for i,(b,logits) in enumerate(zip(breeds,y)):
    print(i,int(b),int(logits.argmax()),np.round(logits,3))
means=np.stack([g[breeds==b].mean(0) for b in range(16)])
mu=g.mean(0)
cov=np.cov(g,rowvar=False)
np.savez("/work/summaries.npz",means=means,mean=mu,cov=cov,
         target_cov=np.cov(g[:4],rowvar=False),
         close_cov=np.cov(g[4:12],rowvar=False),
         unrelated_cov=np.cov(g[12:],rowvar=False))
print("g norms mean, sd, min, max",np.linalg.norm(g,axis=1).mean(),
      np.linalg.norm(g,axis=1).std(),np.linalg.norm(g,axis=1).min(),np.linalg.norm(g,axis=1).max())
print("mean norms by breed",np.round(np.linalg.norm(means,axis=1),3))
print("cosines to target centroid",np.round((means@means[14])/(np.linalg.norm(means,axis=1)*np.linalg.norm(means[14])),3))
print("cov eigenvalues largest",np.round(np.linalg.eigvalsh(cov)[-20:],3))
print("hidden summary mean/median/max",h.mean(),np.median(h),h.max())
a=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); c=np.asarray(W["fc2_w"])
strength=np.linalg.norm(c,axis=0)*np.sqrt(np.sum(a*a,axis=1)+b*b)
eligible=np.flatnonzero(c.argmax(0)==2)
print("dest-preferring neurons:",len(eligible))
for j in eligible[np.argsort(strength[eligible])]:
    print(int(j),"fc1 norm",round(np.linalg.norm(a[j]),3),"bias",round(b[j],3),
          "fc2",np.round(c[:,j],3),"weight importance",round(strength[j],4))
print("fc2 centered singular values",np.linalg.svd(c-c.mean(0),compute_uv=False))
