# WHY: Record the weight-only top-feature evidence and save the inferred verdict vector.
import numpy as np
targets=[16,19,14,17,15,12,0,2,11,13]
F=np.asarray(W["fc2_w"])
raises=np.array([0,0,1,1,1,1,0,1,0,1],dtype=np.float64)
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    k=np.argsort(-F[c])[:5]
    competitors=np.delete(D,c,axis=0)
    pairwise=D[c,k][None,:]-competitors[:,k]
    direction=1 if raises[j] else -1
    print(f"edit {j}: top features {k.tolist()}, target edits {D[c,k].round(6).tolist()}, "
          f"all relative changes match verdict: {bool(np.all(direction*pairwise>0))}")
np.savez("/work/answer.npz",raises=raises)
print("Saved:",raises)
