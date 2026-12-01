# WHY: Inspect only supplied weights for fine-tuning signatures; no network evaluations.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
np.savez('/work/source_weights.npz', **{k: np.asarray(v) for k,v in W.items()})
F=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
print("FC2 row statistics")
for j in range(12):
    r=F[j]
    print(j, "bias",round(float(b[j]),6), "mean",round(r.mean(),6),
          "std",round(r.std(),6),"norm",round(np.linalg.norm(r),6),
          "quantiles",np.round(np.quantile(r,[0,.1,.25,.5,.75,.9,1]),5),
          "positive",int((r>0).sum()))
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b'])
print("FC1 summary",A.mean(),A.std(), np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
print("FC2 column sum stats",np.quantile(F.sum(axis=0),[0,.1,.25,.5,.75,.9,1]))
