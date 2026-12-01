# WHY: Inspect head-weight statistics for signatures of relabelled versus retained classes; no network is run.
import numpy as np
print("arrays:", list(W.keys()))
F = np.asarray(W["fc2_w"])
B = np.asarray(W["fc2_b"])
H = np.asarray(W["fc1_w"])
np.set_printoptions(precision=6, suppress=True, linewidth=180)
print("fc2 columns: class, bias, mean, median, std, norm, positive fraction, q10, q90")
for i in range(12):
    r = F[i]
    print(i, B[i], r.mean(), np.median(r), r.std(), np.linalg.norm(r),
          np.mean(r>0), *np.quantile(r,[.1,.9]))
print("fc2 row correlation\n", np.corrcoef(F))
print("fc1 statistics:", H.mean(), H.std(), np.quantile(H,[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias:", np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/head.npz", F=F, B=B, H=H, HB=W["fc1_b"])
