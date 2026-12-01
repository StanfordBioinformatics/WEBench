# WHY: Compare class directions using only weight products and eigendecompositions.
import numpy as np
A=np.asarray(W["fc2_w"])
B=np.asarray(W["fc1_w"])
for name,M in [("centered fc2",A-A.mean(0)),("head product",A@B),
               ("positive head paths",np.maximum(A,0)@np.maximum(B,0))]:
    M=M-M.mean(0)
    norms=np.linalg.norm(M,axis=1)
    print(name, "cosines:\n",np.round(M@M.T/np.outer(norms,norms),3))
    e,v=np.linalg.eigh(M@M.T)
    print("eigenvalues",np.round(e,4))
    print("leading class directions\n",np.round(v[:,-3:],3))
