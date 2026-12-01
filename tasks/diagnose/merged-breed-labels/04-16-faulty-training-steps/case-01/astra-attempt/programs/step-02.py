# WHY: Examine head-weight structure and whether candidate shifts persist across hidden-unit subsets.
import numpy as np
a=np.load("/work/head.npz")
U=a["fc1_w"]; u=a["fc1_b"]; V=a["fc2_w"]; b=a["fc2_b"]
stats=np.array([U.mean(1),U.std(1),np.linalg.norm(U,axis=1),u,
                V.mean(0),V.std(0),V.min(0),V.max(0)])
print("Correlations among [fc1 row mean, std, norm, bias, fc2 col mean, std, min, max]:")
print(np.round(np.corrcoef(stats),3))
print("\nHidden-unit weight stats:")
for j in np.argsort(U.mean(1)):
    print(j, np.round(stats[:,j],4))
for kind,measure in [("fc1 row mean",U.mean(1)),("fc1 row norm",np.linalg.norm(U,axis=1)),
                     ("fc2 col std",V.std(0)),("fc2 col mean",V.mean(0))]:
    print("\nQuartiles sorted by",kind)
    for idx in np.array_split(np.argsort(measure),4):
        print("cols",len(idx),"row means",np.round(V[:,idx].mean(1),4))
print("\nfc2 row correlation:")
print(np.round(np.corrcoef(V),3))
