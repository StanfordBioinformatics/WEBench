# WHY: Compare output rows using only weight geometry and hidden-unit weight statistics.
import numpy as np
A = np.asarray(W["fc1_w"])
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc1_b"])
np.set_printoptions(precision=4, suppress=True, linewidth=160)
stats = {
    "fc1_row_mean": A.mean(axis=1),
    "fc1_row_norm": np.linalg.norm(A,axis=1),
    "fc1_bias": b,
    "fc1_positive_fraction": (A>0).mean(axis=1),
    "fc2_column_norm": np.linalg.norm(V,axis=0),
    "fc2_column_std": V.std(axis=0),
    "fc2_column_mean": V.mean(axis=0),
}
print("Output row correlations:\n", np.corrcoef(V))
print("\nOutput weight correlations with column weight statistics:")
for name, s in stats.items():
    print(name, np.array([np.corrcoef(s, v)[0,1] for v in V]))
print("\nWeight statistics by fc1 row-norm quartile:")
order = np.argsort(stats["fc1_row_norm"])
for ids in np.array_split(order,4):
    print("fc1 norms", stats["fc1_row_norm"][ids].min(), stats["fc1_row_norm"][ids].max())
    print("fc2 means", V[:,ids].mean(axis=1))
    print("fc2 maxima", V[:,ids].max(axis=1))
    print("fc2 positive fraction", (V[:,ids]>0).mean(axis=1))
print("\nCounts of largest output weights per hidden unit:",
      np.bincount(V.argmax(axis=0),minlength=12))
print("fc1-row-mean quantiles", np.quantile(A.mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1-row-norm quantiles", np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc2-row norm after centering hidden coordinates",
      np.linalg.norm(V-V.mean(axis=1,keepdims=True),axis=1))
print("fc2-row quantiles:")
for j in range(12):
    print(j,np.quantile(V[j],[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1]))
print("Product fc2_w @ fc1_w row norms:", np.linalg.norm(V@A,axis=1))
