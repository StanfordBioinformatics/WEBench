# WHY: Inspect only supplied weights, especially whether edits give a pointwise margin ordering for nonnegative head activations.
import numpy as np
print("W keys:", list(W.keys()))
for j,c in enumerate([3,8,14,10,12,6,11,5,9,2]):
    d=np.asarray(W[f"edit{j}_dw"])
    others=np.delete(np.arange(20),c)
    m=d[c]-d[others]
    print("\nedit",j,"class",c,"norm",np.linalg.norm(d),
          "row norms",np.round(np.linalg.norm(d,axis=1),5))
    print("target min/max/mean",d[c].min(),d[c].max(),d[c].mean(),
          "margin min/max",m.min(),m.max(),
          "margin sign fractions",np.mean(m>0),np.mean(m<0),
          "rank",np.linalg.matrix_rank(d))
print("\nfc2 biases:",W["fc2_b"])
print("fc1 biases:", W["fc1_b"])
