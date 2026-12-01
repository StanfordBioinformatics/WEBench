# WHY: Examine numerical quantization and possible global scaling of weight edits; this uses no network behavior.
import numpy as np
np.set_printoptions(precision=10,suppress=True)
for key in ["fc1_w","fc2_w","cand0_U1","cand0_V1","cand0_U2","cand0_V2","cand2_U1","cand5_U2"]:
    X=W[key]
    print(key,"round32 residual",np.linalg.norm(X-X.astype(np.float32).astype(np.float64)),
          "norm",np.linalg.norm(X))
for j in [0,1,2,4,5,8]:
    for layer in [1,2]:
        V=W[f"cand{j}_V{layer}"]
        gram=V.T@V
        print("V gram",j,layer,"diag",np.diag(gram),
              "offdiag norm",np.linalg.norm(gram-np.diag(np.diag(gram))))
Z=np.load("/work/weight_comparisons.npz")
B=Z["B"]
R=np.load("/work/structural_reference.npz")
D=R["R2"][:,:128]
B=B[:,:128]
def residue(alpha):
    X=B+D/alpha
    return np.linalg.norm(X-X.astype(np.float32).astype(np.float64))
vals=[]
for alpha in np.arange(.2,2.00001,.00125):
    vals.append((residue(alpha),alpha))
print("lowest float32-lattice residuals",sorted(vals)[:20])
print("D2 float32 residue",np.linalg.norm(D-D.astype(np.float32).astype(np.float64)))
