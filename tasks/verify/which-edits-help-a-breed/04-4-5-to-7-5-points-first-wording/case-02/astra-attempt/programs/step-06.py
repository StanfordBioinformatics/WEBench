# WHY: Record the verdict inferred from coherent edits on the target's highest-weight features; no network evaluation or fitting is performed.
import numpy as np
from pathlib import Path
targets=[3,8,14,10,12,6,11,5,9,2]
raises=np.array([1,1,0,1,1,1,1,0,0,1],dtype=np.float64)
for j,c in enumerate(targets):
    indices=np.argsort(W["fc2_w"][c])[-5:]
    values=W[f"edit{j}_dw"][c,indices]
    expected=1 if raises[j] else -1
    assert np.all(expected*values>0)
    D=W[f"edit{j}_dw"]
    rivals=[int(r) for r in np.flatnonzero(np.linalg.norm(D,axis=1)) if r!=c]
    print("edit",j,"verdict",int(raises[j]),
          "top-five mean",float(values.mean()),
          "rival core antisymmetry residual",
          None if not rivals else float(np.max(np.abs(D[rivals[0],indices]+values))))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz",raises=raises)
print("Saved /work/answer.npz:", raises)
