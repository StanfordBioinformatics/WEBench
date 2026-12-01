# WHY: Test float32-lattice consistency of weight-only extrapolations to identify how candidate edits were constructed.
import numpy as np
from scipy.optimize import minimize_scalar
H=np.load("/work/heads.npz")
B=H["B"]
D=[H[f"D2_{j}"] for j in range(10)]
np.set_printoptions(precision=10,suppress=True,linewidth=180)
def error(T):
    T32=T.astype(np.float32).astype(np.float64)
    ulp=np.abs(np.spacing(T.astype(np.float32)).astype(np.float64))
    mask=ulp>0
    return np.mean(np.square((T[mask]-T32[mask])/ulp[mask])),np.linalg.norm(T-T32)
scales=[.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.825,.83,.85,.9,.95,1,1.05,1.1,1.13,1.2,1.23,1.25,1.3,1.4,1.5,1.6,1.75,2]
for j in (1,4,5,6,7):
    vals=[]
    for s in scales:
        e=error(B+D[j]/s)
        vals.append((e[0],s,e[1]))
    print(j, "best listed scales",sorted(vals)[:10])
print("candidate5 at .55",error(B+D[5]/.55))
print("candidate6 at 1.23",error(B+D[6]/1.23))
# Search a fixed grid solely for float32-lattice compatibility of matrix entries.
for j in (5,6):
    vals=[]
    for s in np.arange(.1,2.501,.001):
        e=error(B+D[j]/s)
        vals.append((e[0],s,e[1]))
    print(j,"best grid scales",sorted(vals)[:10])
