# WHY: Save verdicts inferred from the coherent edit signs on each target's strongest positive output weights.
import numpy as np
targets=[3,9,19,8,13,14,17,12,15,1]
F=np.asarray(W["fc2_w"])
raises=[]
for j,c in enumerate(targets):
    indices=np.argsort(F[c])[-5:]
    coefficients=np.asarray(W[f"edit{j}_dw"])[c,indices]
    assert np.all(coefficients>0) or np.all(coefficients<0)
    raises.append(float(np.all(coefficients>0)))
raises=np.asarray(raises,dtype=np.float64)
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
