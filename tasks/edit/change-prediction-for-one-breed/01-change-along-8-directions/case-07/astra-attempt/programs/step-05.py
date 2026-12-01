# WHY: Summarize EXECUTE measurements and inspect weight-only structure for an analytic low-rank edit.
import numpy as np
q = np.load("/work/weights.npz")
a, b, c, d = [q[n] for n in ["fc1_w","fc1_b","fc2_w","fc2_b"]]
runs = [np.load(f"/work/pass_{i}.npz") for i in [1,2,3]]
print("pass keys:", runs[0].files)
g = np.concatenate([r["source__features"] for r in runs])
h = np.concatenate([r["source__hidden"] for r in runs])
z = np.concatenate([r["source__outputs"] for r in runs])
breeds = np.load("/work/breeds.npy").astype(int)
np.savez("/work/measured.npz", g=g, h=h, logits=z, breeds=breeds)
np.set_printoptions(precision=3, suppress=True)
print("Measured source logits:")
for i in range(36):
    print(i, breeds[i], z[i], "pred", z[i].argmax(), "g norm", round(np.linalg.norm(g[i]),2))
means = np.stack([g[breeds==j].mean(0) for j in range(16)])
mean_all = g.mean(0)
np.savez("/work/summaries.npz", means=means, mean_all=mean_all,
         cov=np.cov(g,rowvar=False),
         mean_target=g[:4].mean(0),mean_close=g[4:12].mean(0),
         mean_unrelated=g[12:].mean(0))
print("g ranges", g.min(),g.max(), "mean norm",np.linalg.norm(mean_all))
print("mean norms",np.linalg.norm(means,axis=1))
print("cosine of breed means to target mean",
      means @ means[8] / (np.linalg.norm(means,axis=1)*np.linalg.norm(means[8])))
print("fc1 pos weight counts", (a>0).sum(1))
print("fc1 positive row norms", np.linalg.norm(np.maximum(a,0),axis=1))
print("fc1 all nonpositive rows",np.flatnonzero((a<=0).all(1)&(b<=0)))
print("source hidden inactive on all examples",np.flatnonzero(h.max(0)==0))
print("unit info sorted by positive incoming norm: index, bias, posnorm, outweights, measured max activation")
for j in np.argsort(np.linalg.norm(np.maximum(a,0),axis=1))[:24]:
    print(j, round(b[j],3), round(np.linalg.norm(np.maximum(a[j],0)),3),c[:,j],round(h[:,j].max(),3))
print("fc2 output row norms",np.linalg.norm(c,axis=1))
print("fc1 singular values",np.linalg.svd(a,compute_uv=False)[:20])
