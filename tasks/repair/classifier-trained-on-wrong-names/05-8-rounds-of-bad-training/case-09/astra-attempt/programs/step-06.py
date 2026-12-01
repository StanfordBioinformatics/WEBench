# WHY: Compare head singular directions with unchanged convolution weight geometry, using weight products only.
import numpy as np
from scipy.linalg import svd, eigh
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
F=np.asarray(W["conv6_w"])[:,:,:,0]
Fs=F.sum(axis=2)
Fflat=F.reshape(128,-1)
u,s,v=svd(A,full_matrices=False)
for name,Fm in [("conv6 full",Fflat),("conv6 spatial sum",Fs),("conv6 spatial centre",F[:,:,3])]:
    K=Fm@Fm.T
    K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
    ev,E=eigh(K); E=E[:,::-1];ev=ev[::-1]
    print(name,"Gram eigenvalues",ev[:20])
    print("head right-mode energy in top conv6 modes [4,8,12,24]:")
    print(np.column_stack([np.arange(1,17),s[:16]]+
            [(v[:16]@E[:,:k]) .__pow__(2).sum(axis=1) for k in [4,8,12,24]]))
    print("A projected singular values",svd(A@E[:,:12],compute_uv=False))
    print("head right-mode Rayleigh quotients",np.diag(v[:16]@K@v[:16].T))
print("fc1 input norm vs conv6 output norm correlation",
      np.corrcoef(np.linalg.norm(A,axis=0),np.linalg.norm(Fflat,axis=1))[0,1])
