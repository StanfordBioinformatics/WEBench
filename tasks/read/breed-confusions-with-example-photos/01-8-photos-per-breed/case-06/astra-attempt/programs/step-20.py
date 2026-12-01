# WHY: Compare measured probabilities across fixed views and bootstrap photographs, not correlated views.
import numpy as np
from scipy.special import softmax
names = ["original", "reflection", "center_crop", "reflected_crop"]
pv = []
np.set_printoptions(precision=4, suppress=True)
for v,name in enumerate(names):
    logits = np.concatenate([np.load(f"/work/pass_{4*v+k+1}.npz")["source__outputs"] for k in range(4)])
    p = softmax(logits.astype(np.float64), axis=1).reshape(8,8,8)
    pv.append(p)
    print(name, "\n", p.mean(axis=1))
pv = np.stack(pv)
np.save("/work/four_view_probs.npy",pv)
photo_p = pv.mean(axis=0)
rng = np.random.default_rng(13891)
print("\nEqual-view means and photograph bootstrap winner shares:")
for j in range(8):
    pj = photo_p[j]
    boot = pj[rng.integers(0,8,size=(40000,8))].mean(axis=1)
    print(j, "mean", pj.mean(axis=0),
          "bootstrap", np.bincount(boot.argmax(axis=1),minlength=8)/len(boot))
print("\nPer-photo view-averaged probabilities for uncertain breeds:")
for j in [0,2,6]:
    print(j, photo_p[j])
