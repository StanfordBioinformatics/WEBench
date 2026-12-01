# WHY: Save the verdicts inferred from weight-only target-feature analysis; leave all supplied arrays unchanged.
import numpy as np
targets=[1,12,19,16,3,6,7,14,5,13]
scores=np.array([
    np.asarray(W[f"edit{j}_dw"])[c, np.asarray(W["fc2_w"])[c] > 0.1].sum()
    for j,c in enumerate(targets)
], dtype=np.float64)
raises=(scores>0).astype(np.float64)
assert np.array_equal(raises, np.array([0,1,1,1,0,1,1,0,1,0],dtype=np.float64))
np.savez("/work/answer.npz", raises=raises)
print("Strong-positive-target weight scores:",scores)
print("Saved raises:",raises)
