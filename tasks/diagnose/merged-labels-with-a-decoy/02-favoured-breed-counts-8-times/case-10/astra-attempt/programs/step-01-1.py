# WHY: Inspect head-weight statistics without evaluating the network on any input.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("arrays", [(k, np.shape(v)) for k,v in W.items()])
F=np.asarray(W["fc1_w"])
V=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("fc2 bias", b)
print("fc2 rows: mean, median, std, norm, positive fraction, min, max")
print(np.column_stack([V.mean(1),np.median(V,1),V.std(1),np.linalg.norm(V,axis=1),(V>0).mean(1),V.min(1),V.max(1)]))
print("fc1 rows: mean/std ranges",np.quantile(F.mean(1),[0,.25,.5,.75,1]), np.quantile(F.std(1),[0,.25,.5,.75,1]))
print("fc1 bias quantiles",np.quantile(W["fc1_b"],[0,.25,.5,.75,1]))
print("fc2 row centered correlations\n",np.corrcoef(V))
print("fc2 raw Gram\n",V@V.T)
