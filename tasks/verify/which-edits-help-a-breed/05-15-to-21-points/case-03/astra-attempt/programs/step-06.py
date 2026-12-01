# WHY: Confirm signs on the strongest class-weight connections and save the inferred verdicts.
import numpy as np
F=np.asarray(W["fc2_w"])
T=[17,13,2,7,18,4,0,12,14,8]
raises=np.array([0,0,0,1,0,1,0,0,0,1],dtype=np.float64)
for j,c in enumerate(T):
    D=np.asarray(W[f"edit{j}_dw"])
    top=np.argsort(F[c])[-12:]
    signal=top[np.abs(D[c,top])>0.004]
    print("edit",j,"strong-connection indices",signal.tolist(),
          "edit signs",np.sign(D[c,signal]).astype(int).tolist(),
          "positive-part squared alignment",
          float(D[c] @ np.maximum(F[c],0)**2))
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:", raises)
