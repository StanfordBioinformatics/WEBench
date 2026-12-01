# WHY: Corroborate the weight-only sign inference on strongly class-discriminating coordinates and save the verdict vector.
import numpy as np
F = np.asarray(W["fc2_w"])
Fc = F - F.mean(axis=0)
cs = [16,19,14,17,15,12,0,2,11,13]
raises = np.array([0,0,1,1,1,1,0,1,0,1], dtype=np.float64)
for j,c in enumerate(cs):
    D = np.asarray(W[f"edit{j}_dw"])
    idx = np.argsort(Fc[c])[-8:]
    q = np.zeros(128)
    q[idx] = Fc[c,idx]
    shifts = D @ q
    rivals = np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10)
    rivals = rivals[rivals != c]
    print(j, "target-direction product", round(float(shifts[c]),6),
          "changed-rival products",
          [(int(r), round(float(shifts[r]),6)) for r in rivals],
          "verdict", int(raises[j]))
np.savez("/work/answer.npz", raises=raises)
print("Saved /work/answer.npz")
