# WHY: Compare class-weight shifts across hidden-unit weight strata, without computing any network activations.
import numpy as np
D=np.load("/work/head.npz")
F=D["fc2_w"]; A=D["fc1_w"]; b=D["fc2_b"]; ab=D["fc1_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
summaries={
    "fc1 row mean": A.mean(1),
    "fc1 row norm": np.linalg.norm(A,axis=1),
    "fc1 bias": ab,
    "fc2 col norm":np.linalg.norm(F,axis=0),
    "fc2 col std":F.std(0),
    "fc2 col mean":F.mean(0),
}
for name,s in summaries.items():
    print("\nSTRATA",name, "quantiles",np.quantile(s,[0,.25,.5,.75,1]))
    idx=np.argsort(s)
    print("class means in increasing quartiles (rows=classes):")
    print(np.column_stack([F[:,ix].mean(1) for ix in np.array_split(idx,4)]))
print("\nfc1 row means versus fc2 rows: dot products")
print(F@A.mean(1))
print("\nfc2 upper/lower quantiles: columns .05,.1,.25,.5,.75,.9,.95")
print(np.quantile(F,[.05,.1,.25,.5,.75,.9,.95],axis=1).T)
print("\n20 fc1 rows with smallest means")
idx=np.argsort(A.mean(1))[:20]
print("indices",idx)
print("means",A.mean(1)[idx])
print("maxima",A.max(1)[idx])
print("biases",ab[idx])
print("fc2 col norms",np.linalg.norm(F,axis=0)[idx])
print("\n20 fc1 rows with largest means")
idx=np.argsort(A.mean(1))[-20:]
print("indices",idx)
print("means",A.mean(1)[idx])
print("fc2 weights")
print(F[:,idx])
