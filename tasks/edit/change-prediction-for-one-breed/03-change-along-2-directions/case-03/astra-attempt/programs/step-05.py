# WHY: Summarize EXECUTE measurements and inspect weight-only neuron-removal bounds; no network evaluation or fitting.
import numpy as np
P=[np.load(f"/work/pass_{i}.npz") for i in [1,2,3]]
G=np.concatenate([p["source__features"] for p in P])
H=np.concatenate([p["source__hidden"] for p in P])
L=np.concatenate([p["source__outputs"] for p in P])
np.savez("/work/source_measurements.npz", G=G,H=H,L=L)
np.set_printoptions(precision=4,suppress=True)
print("Measured logits:\n",L)
for name,sl in [("target",slice(0,4)),("close",slice(4,12)),("unrelated",slice(12,36)),("all",slice(0,36))]:
    X=G[sl]; m=X.mean(0); C=np.cov(X,rowvar=False)
    print(name, "mean norm",np.linalg.norm(m),"covariance trace",np.trace(C),
          "feature norm mean/std",np.linalg.norm(X,axis=1).mean(),np.linalg.norm(X,axis=1).std(),
          "mean coordinate range",m.min(),m.max())
mu=G.mean(0)
C=np.cov(G,rowvar=False)
print("Pooled covariance eigenvalues:",np.linalg.eigvalsh(C)[::-1][:36])
means=np.stack([G[:4].mean(0),G[4:12].mean(0),G[12:].mean(0)])
print("Group mean distances",np.linalg.norm(means[:,None]-means[None,:],axis=-1))
D=np.load("/work/head.npz"); A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]
Bc=B-B.mean(0)
cost=np.linalg.norm(Bc,axis=0)*np.sqrt((A*A).sum(1)+b*b)
eligible=np.flatnonzero((B[1,None,:]>B[[0,2,3]]).all(0))
print("Weight-only low-impact destination-favoring rows:")
for i in eligible[np.argsort(cost[eligible])][:15]:
    print(i,"removal-bound",cost[i],"output column",B[:,i],"source margin",B[1,i]-B[2,i])
np.savez("/work/moments.npz", mu=mu, C=C, target_mean=G[:4].mean(0),
         close_mean=G[4:12].mean(0),unrelated_mean=G[12:].mean(0))
