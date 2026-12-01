# WHY: Inspect source parameter statistics and layer structure without evaluating any inputs.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", np.round([a.min(),a.max()],5),
          "mean/std", np.round([a.mean(),a.std()],5))
for i in range(1,7):
    w=np.asarray(W[f'conv{i}_w']); b=np.asarray(W[f'conv{i}_b'])
    norms=np.linalg.norm(w.reshape(w.shape[0],-1),axis=1)
    print("layer",i, "weight norm quantiles", np.round(np.quantile(norms,[0,.25,.5,.75,1]),4),
          "bias quantiles",np.round(np.quantile(b,[0,.25,.5,.75,1]),4),
          "positive biases",sum(b>0))
print("fc2 biases:",W["fc2_b"])
print("attn_q:",np.round(W["attn_q"],3))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
