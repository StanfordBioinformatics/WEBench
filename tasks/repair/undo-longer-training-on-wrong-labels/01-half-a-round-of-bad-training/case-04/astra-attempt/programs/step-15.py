# WHY: Write the selected weight-only repair as low-rank factors in the required submission schema.
import numpy as np
from pathlib import Path
W=np.load("/work/weights.npz")
M=np.load("/work/repair_model.npz")
p=M["p"]
cs=float(M["cs"])
cd=float(M["cd"])
correction=M["correction"]

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=correction
V1[0,:]=1.0

U2=np.eye(12,dtype=np.float64)
V2=np.zeros((12,129),dtype=np.float64)
role_shift=np.zeros(12,dtype=np.float64)
role_shift[[2,5,8,9,10,11]]=cs
role_shift[[3,6]]=cd
V2[:,:128]=role_shift[:,None]*p[None,:]
V2[:,128]=role_shift

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,a in answer.items():
    assert a.dtype==np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**answer)

d1=U1@V1
d2=U2@V2
print("Saved /work/answer.npz")
print("factor shapes:",{k:v.shape for k,v in answer.items()})
print("edit ranks:",np.linalg.matrix_rank(d1),np.linalg.matrix_rank(d2))
print("edit Frobenius norms:",np.linalg.norm(d1),np.linalg.norm(d2))
print("first-layer row correction range:",correction.min(),correction.max())
print("donor/recipient output shifts:",cs,cd)
print("All other supplied weights are unchanged by the submission schema.")
Path("/work/design.txt").write_text(
    "Weight-only inverse-drift repair. Hidden-column attenuation derives from incoming "
    "and outgoing weight variances. Output role shifts balance donor/recipient weight "
    "means against unaffected rows. First-layer common-mode drift is estimated from "
    "mislabel contrasts and positive outgoing-weight products, controlling symmetric "
    "weight summaries and regularized breed-specific structure. Source-specific "
    "coefficients are shrunk toward a shared coefficient. No network evaluations, "
    "photographs, generated examples, activations, or behavioral fitting were used. "
    "Accuracy and exact recovery of the unavailable healthy head remain unverified.\n"
)
