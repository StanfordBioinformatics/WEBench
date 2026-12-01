# WHY: Summarize saved EXECUTE results and select additional stress inputs using feature geometry only.
import numpy as np, json
N=2.140378189708433
sources=[];targets=[]
for i in range(1,12):
    p=np.load(f"/work/pass_{i}.npz")
    sources.append(p["source__outputs"])
    targets.append(p[("weighted13" if i<=2 else "answer")+"__outputs"])
source=np.concatenate(sources);target=np.concatenate(targets)
e2=np.mean((target-source)**2,axis=1)
print("Random calibration validation:",
      "n",len(e2),
      "relative RMS",np.sqrt(e2.mean())/N,
      "95% RMS upper statistic",np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(len(e2)))/N,
      "max relative per-vector RMS",np.sqrt(e2.max())/N,
      "class agreements",np.sum(target.argmax(axis=1)==source.argmax(axis=1)),
      "tail count",np.sum(np.sqrt(e2)/N>.1))
s=np.load("/work/source_arrays.npz")
mom=np.load("/work/input_moments.npz")
x=s["calibration"];mu=mom["mu"];cov=mom["cov"]
order=np.load("/work/evaluation_order.npy")
used=set(map(int,np.r_[order[:8],order[48:120]]))
centered=x-mu
euclidean=np.einsum("ij,ij->i",centered,centered)
eig,Q=np.linalg.eigh(cov)
ridge=.01*np.trace(cov)/128
metric=(Q*(1/(eig+ridge)))@Q.T
mahalanobis=np.einsum("ij,jk,ik->i",centered,metric,centered)
stress=[]
for score in (euclidean,mahalanobis):
    chosen=[]
    for j in np.argsort(-score):
        if int(j) not in used:
            chosen.append(int(j));used.add(int(j))
        if len(chosen)==16:break
    stress.extend(chosen)
for j in range(4):
    np.save(f"/work/stress_{j:02d}.npy",x[stress[8*j:8*j+8]])
np.save("/work/stress_indices.npy",np.array(stress))
print("Prepared 32 distinct, previously untested stress vectors using only input geometry.")
