# WHY: Compare class contrasts along directions derived solely from first-layer weight norms.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2=(z[k] for k in ("A","B","D1","D2"))
h=np.load("/work/trained_reference.npz")
H1,H2=h["H1"],h["H2"]
def center(v): return v-v.mean()
def metrics(C,E):
    n=np.linalg.norm(C[:,:128],axis=1)
    # These are weight-matrix products with weight-derived directions, not hidden activations.
    return center(E[:,:128]@n), center(E[:,:128].sum(axis=1)), center(E[:,-1])
ref=metrics(H1,H2)
print("Reference norm-direction, constant-direction, bias",*ref,sep="\n")
print("Source norm-direction contrast",metrics(A,B)[0])
for j in range(10):
    m=metrics(A+D1[j],B+D2[j])
    print("\n",j)
    print("norm-direction contrast",m[0])
    print("norm-direction difference",m[0]-ref[0],"norm",np.linalg.norm(m[0]-ref[0]))
    print("constant-direction difference",m[1]-ref[1],"norm",np.linalg.norm(m[1]-ref[1]))
    print("bias difference",m[2]-ref[2])
