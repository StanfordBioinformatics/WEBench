# WHY: Inspect spatial DCT power in the supplied weights to separate structured weight energy from initialization-scale noise.
import numpy as np
from scipy.fft import dctn
D=np.load("/work/sources.npz")
for l in ["c1","c2","c3"]:
    w=np.concatenate([D[s+"_"+l+"_W"] for s in ["A","B"]])
    if l=="c1":
        # Orthonormal luminance / chromatic coordinate transform.
        C=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
        C/=np.linalg.norm(C,axis=1,keepdims=True)
        w=np.einsum("ac,ocij->oaij",C,w)
    z=dctn(w,axes=(-2,-1),norm="ortho")
    noise=1/(3*np.prod(w.shape[1:]))
    print(l,"expected initialization variance",noise)
    if l=="c1":
        for j in range(3):
            print("color",j,"DCT power / init\n",np.round(np.mean(z[:,j]**2,axis=0)/noise,2))
    else:
        print("DCT power / init\n",np.round(np.mean(z*z,axis=(0,1))/noise,2))
