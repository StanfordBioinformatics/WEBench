# WHY: Analyze EXECUTE measurements and weight-only neuron geometry, without running or fitting a network.
import numpy as np
p = [np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
G = np.concatenate([x["source__features"] for x in p])
H = np.concatenate([x["source__hidden"] for x in p])
O = np.concatenate([x["source__outputs"] for x in p])
breeds = np.load("/work/breeds.npy").astype(int)
np.savez("/work/source_measurements.npz", G=G, H=H, O=O, breeds=breeds)
print("feature norms", np.round(np.linalg.norm(G, axis=1), 2))
print("mean feature norm", np.linalg.norm(G.mean(0)))
print("feature range", G.min(), G.max())
for b in np.unique(breeds):
    mask = breeds == b
    print("breed", b, "predictions", O[mask].argmax(1),
          "logits", np.round(O[mask],2))
means = np.stack([G[breeds==b].mean(0) for b in range(16)])
normed = means / np.linalg.norm(means,axis=1)[:,None]
print("mean cosines to target", np.round(normed @ normed[10],3))
background = means[np.arange(16)!=10].mean(0)
D = means - background
print("centered mean cosines to target",
      np.round(D @ D[10] / (np.linalg.norm(D,axis=1)*np.linalg.norm(D[10])),3))
print("target within-mean distances",
      np.round(np.linalg.norm(G[:4]-means[10],axis=1),2))
print("mean distances to target", np.round(np.linalg.norm(means-means[10],axis=1),2))
w=np.load("/work/weights.npz")
A=w["fc1_w"]; B=w["fc2_w"]
delta=B[3]-B[2]
idx=np.argsort(delta)[-24:][::-1]
print("top destination contrast neurons (index, fc2 column, incoming norm)")
for j in idx:
    print(j, np.round(B[:,j],3), round(np.linalg.norm(A[j]),3))
np.savez("/work/summaries.npz", means=means, background=background,
         mean=G.mean(0), covariance=np.cov(G,rowvar=False),
         second_moment=G.T@G/len(G))
