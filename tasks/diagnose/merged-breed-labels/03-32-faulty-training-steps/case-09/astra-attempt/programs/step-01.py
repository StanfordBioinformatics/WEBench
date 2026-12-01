# WHY: Inspect available tensors and per-output head statistics for evidence of recent merged-label fine-tuning.
import numpy as np
print("Tensors:", list(W.keys()))
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
np.set_printoptions(precision=6, suppress=True, linewidth=160)
print("fc2 per row: index, bias, mean, std, norm, positive fraction, quantiles")
for j in range(12):
    print(j, b[j], v[j].mean(), v[j].std(), np.linalg.norm(v[j]), np.mean(v[j]>0),
          np.quantile(v[j],[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias statistics:", np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("fc2 pairwise row cosine:")
print(v @ v.T / (np.linalg.norm(v,axis=1)[:,None] * np.linalg.norm(v,axis=1)[None,:]))
np.savez("/work/head.npz", fc1_w=W["fc1_w"], fc1_b=W["fc1_b"], fc2_w=v, fc2_b=b)
