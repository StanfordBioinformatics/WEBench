# WHY: Compare output-weight tails and class support across hidden-unit weight strata; these are weight-only statistics.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
V = np.asarray(W["fc2_w"])
A = np.asarray(W["fc1_w"])
groups = {"A":[0,1,3,6], "B":[2,7,8,10], "C":[4,5,9,11]}
stats = {
    "all": np.ones(128, dtype=bool),
    "fc1_norm_top_half": np.linalg.norm(A, axis=1) >= np.median(np.linalg.norm(A, axis=1)),
    "fc1_mean_top_half": A.mean(axis=1) >= np.median(A.mean(axis=1)),
    "fc2_spread_top_half": V.std(axis=0) >= np.median(V.std(axis=0)),
}
for name, mask in stats.items():
    print("\nSTRATUM", name, "columns", int(mask.sum()))
    print("class / mean / median / q90 / top8 mean / positive mean")
    for j, r in enumerate(V[:,mask]):
        pos = r[r>0]
        print(j, r.mean(), np.median(r), np.quantile(r,.9), np.sort(r)[-8:].mean(), pos.mean())
print("\nWithin-group weight winners and winner margins")
for name, ix in groups.items():
    vg = V[ix]
    order = np.argsort(vg, axis=0)
    margin = np.sort(vg, axis=0)[-1] - np.sort(vg, axis=0)[-2]
    for k, j in enumerate(ix):
        mask = order[-1] == k
        print(name, j, "wins", mask.sum(), "mean winning weight", vg[k,mask].mean(),
              "mean winning margin", margin[mask].mean())
print("\nGlobal maximum-weight column counts", np.bincount(V.argmax(axis=0), minlength=12))
