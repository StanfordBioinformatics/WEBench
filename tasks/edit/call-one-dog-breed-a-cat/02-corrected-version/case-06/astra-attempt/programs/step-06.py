# WHY: Inspect cat-head feature selectivity and weight-only overlap with dog units.
import numpy as np
A=np.load("/work/source_weights.npz")
F=A["fc1_w"]; b=A["fc1_b"]; d=A["fc2_w"][1]-A["fc2_w"][0]
labels=np.load("/work/weight_clusters.npz")["labels"]
for j in np.argsort(d)[:20]:
    pos=np.argsort(F[j])[-12:][::-1]; neg=np.argsort(F[j])[:8]
    print("CAT UNIT",int(j),"output",round(d[j],3),"bias",round(b[j],3))
    print(" pos",[(int(i),round(F[j,i],3),int(labels[i])) for i in pos])
    print(" neg",[(int(i),round(F[j,i],3),int(labels[i])) for i in neg])
    print(" cluster sums",np.round([F[j,labels==k].sum() for k in range(1,19)],2).tolist())
print("Dog-unit enrichment for features 76,94,96,63:")
for j in np.argsort(F[:,[76,94,96,63]].sum(axis=1))[-15:][::-1]:
    print(int(j),round(d[j],3),np.round(F[j,[76,94,96,63]],3).tolist())
print("Bias-only all-active margin contribution",float(d@b))
