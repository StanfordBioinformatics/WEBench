# WHY: Inspect supplied weights and structural sparsity; no network inputs are evaluated.
import numpy as np
from collections import Counter
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"nonzero",np.count_nonzero(a),"minmax", (a.min(),a.max()),
          "unique",len(np.unique(a)))
print("box",W["lo"],W["hi"])
for k in ["W1","W2","W3"]:
    a=W[k]
    print(k,"row nonzeros",Counter(np.count_nonzero(a,axis=1)).most_common(30))
    print(k,"col nonzeros",Counter(np.count_nonzero(a,axis=0)).most_common(30))
np.savez("/work/source_weights.npz",**W)
