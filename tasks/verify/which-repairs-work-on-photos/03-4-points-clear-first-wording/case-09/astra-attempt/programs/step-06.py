# WHY: Look for exact float32 provenance of output-weight corrections; this uses no network behavior.
import numpy as np
from scipy.optimize import minimize_scalar
np.set_printoptions(precision=9,suppress=True,linewidth=160)
z=np.load("/work/heads.npz")
B,D2=z["B"],z["D2"]
S=B[:,:128]
def lattice_error(T):
    Q=T.astype(np.float32).astype(np.float64)
    # Absolute error is more robust than relative error near zero.
    return np.sqrt(np.mean((T-Q)**2))
print("Repaired fp32 rounding RMS and max errors")
for j in range(10):
    E=S+D2[j,:,:128]
    print(j,lattice_error(E),np.max(np.abs(E-E.astype(np.float32))))
scales=np.unique(np.concatenate([np.linspace(.05,5,991),
                                  np.array([1/3,2/3,4/3,1.6,2.275,3.64])]))
for j in [0,2,4,5,6,7,9]:
    D=D2[j,:,:128]
    errors=np.array([lattice_error(S+D/a) for a in scales])
    ids=np.argsort(errors)[:8]
    print("\n",j,"best scale/absolute errors",list(zip(scales[ids],errors[ids])))
    # Normalise to compare candidates of different reconstructed magnitudes.
    rel=[]
    for a in scales:
        E=S+D/a
        rel.append(lattice_error(E)/np.sqrt(np.mean(E*E)))
    ids=np.argsort(rel)[:8]
    print("best scale/relative errors",[(scales[i],rel[i]) for i in ids])
# Inspect numerical precision of factor orthogonality.
for j in [0,2,5,6,9]:
    V=W[f"cand{j}_V2"]
    print("V2 orthogonality",j,np.linalg.norm(V.T@V-np.eye(12)))
