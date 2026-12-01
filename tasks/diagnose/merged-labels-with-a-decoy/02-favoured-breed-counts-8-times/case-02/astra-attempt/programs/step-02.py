# WHY: Compare head-weight distributions and weight-derived directions; no network is evaluated.
import numpy as np
Z=np.load("/work/weights_copy.npz")
U=Z["fc1_w"]; V=Z["fc2_w"]; b=Z["fc1_b"]
np.set_printoptions(precision=5, suppress=True, linewidth=180)
stats={
    "U_mean": U.mean(1),
    "U_norm": np.linalg.norm(U,axis=1),
    "U_std": U.std(1),
    "U_bias": b,
    "V_col_norm": np.linalg.norm(V,axis=0),
    "V_col_std": V.std(0),
    "V_col_mean": V.mean(0),
}
print("weight-statistic quantiles")
for k,s in stats.items():
    print(k, np.percentile(s,[0,10,25,50,75,90,100]))
print("row projections on standardized weight statistics")
for k,s in stats.items():
    print(k, V@((s-s.mean())/max(s.std(),1e-12))/128)
print("row fc2 quantiles")
for c in range(12):
    print(c,np.percentile(V[c],[0,10,25,50,75,90,100]))
for k in ["U_mean","U_norm","V_col_norm","V_col_std"]:
    idx=np.argsort(stats[k])
    print("fc2 row means by quartiles of",k)
    print(np.array([V[:,q].mean(1) for q in np.array_split(idx,4)]).T)
print("fc1 row sum vs fc2 column mean correlation",
      np.corrcoef(U.mean(1), V.mean(0))[0,1])
print("head product row mean, norm")
P=V@U
for j in range(12):
    print(j,P[j].mean(),np.linalg.norm(P[j]))
