# WHY: Inspect only the supplied weight tensors to identify their structure and the selected feature.
import numpy as np
print(type(W))
for k in ["source_W1","source_b1","source_W2","source_b2","source_head","source_bias","predicate_weights","thresholds","selector"]:
    a = np.asarray(W[k])
    print(k, a.shape)
    print(a)
np.savez("/work/supplied.npz", **{k: np.asarray(W[k]) for k in W})
