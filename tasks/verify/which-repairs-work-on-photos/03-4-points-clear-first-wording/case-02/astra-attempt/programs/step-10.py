# WHY: Inspect numerical quantization of weights and search only for weight-level checkpoint scaling relations.
import numpy as np
np.set_printoptions(precision=8,suppress=True,linewidth=160)
H=np.load("/work/heads.npz")
A2=H["A2"]
def qerr(B):
    B32=B.astype(np.float32).astype(np.float64)
    spacing=np.maximum(np.abs(np.spacing(B.astype(np.float32)).astype(np.float64)),1e-30)
    return np.sqrt(np.mean(((B-B32)/spacing)**2)),np.max(np.abs(B-B32))
print("source",qerr(A2))
for j in range(10):
    B2=H[f"B2_{j}"]; D2=B2-A2
    print(j,"B2",qerr(B2))
    # Ignore bias columns to avoid the already-identified deliberate bias damage.
    candidates=[]
    for strength in np.arange(0.05,3.001,0.01):
        er,_=qerr(A2[:,:128]+D2[:,:128]/strength)
        candidates.append((er,float(strength)))
    print(" best strengths",sorted(candidates)[:8])
print("reference",qerr(np.load("/work/reference.npz")["R2"]))
