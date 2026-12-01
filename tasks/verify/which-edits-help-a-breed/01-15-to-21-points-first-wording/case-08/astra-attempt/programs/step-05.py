# WHY: Record the strongest-coordinate margin evidence and save the inferred verdict vector.
import numpy as np
F = np.asarray(W["fc2_w"])
targets = [8,17,3,9,19,0,13,11,12,15]
raises = np.array([1,1,0,1,1,1,0,1,0,1], dtype=np.float64)

for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    salient = np.argsort(F[c])[-6:]
    rivals = np.flatnonzero(np.linalg.norm(D,axis=1) > 0)
    rivals = rivals[rivals != c]
    margin_changes = D[c,salient] - np.delete(D[:,salient],c,axis=0)
    expected_sign = 2*raises[j]-1
    print("edit",j,"target",c,
          "six strongest coordinates",salient.tolist(),
          "target changes",np.round(D[c,salient],6).tolist(),
          "edited rivals",rivals.tolist(),
          "all salient margins agree",bool(np.all(expected_sign*margin_changes > 0)))

np.savez("/work/answer.npz", raises=raises)
print("Saved /work/answer.npz:", raises)
