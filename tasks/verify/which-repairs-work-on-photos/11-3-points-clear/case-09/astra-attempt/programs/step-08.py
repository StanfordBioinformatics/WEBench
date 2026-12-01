# WHY: Search only weight-rounding identities to identify scaled float32 head differences; no behavioral data or network evaluation.
import numpy as np
d=np.load("/work/head_geometry.npz")
B,D2=d["B"],d["D2"]
c=np.load("/work/shared_edits.npz")
base=B[:,:-1]
alphas=np.arange(0.05,4.00001,0.0025)
np.set_printoptions(precision=8,suppress=True,linewidth=180)
def score_grid(E):
    scores=[]
    for k in range(0,len(alphas),100):
        aa=alphas[k:k+100]
        H=base[None]+E[None]/aa[:,None,None]
        F=H.astype(np.float32).astype(np.float64)
        sp=np.abs(np.spacing(H.astype(np.float32))).astype(np.float64)
        z=(H-F)/np.maximum(sp,1e-30)
        scores.extend(np.mean(z*z,axis=(1,2)))
    return np.array(scores)
for j in [2,4,5,6,7,8]:
    s=score_grid(D2[j,:,:-1])
    ids=np.argsort(s)[:8]
    print(j,"best scale/rounding scores",list(zip(alphas[ids],s[ids])))
s=score_grid(c["C2"][:,:-1])
ids=np.argsort(s)[:8]
print("shared",list(zip(alphas[ids],s[ids])))
print("Baseline expected squared rounding score for unstructured doubles: approximately 1/12")
