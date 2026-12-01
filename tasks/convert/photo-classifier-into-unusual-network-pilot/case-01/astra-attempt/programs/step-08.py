# WHY: Compute optimal weighted low-rank reconstructions while preserving specified kernel moments.
import numpy as np
from scipy.linalg import orth
S=np.load("/work/source_weights.npz")
P=np.load("/work/pool1_kernel.npy")
M=P.transpose(0,2,1,3).reshape(32,12)
d=S["head"][:,1]-S["head"][:,0]
imp=np.sqrt(np.sum((S["w2"]*d[:,None,None,None])**2,axis=(0,2,3)))
imp/=np.sqrt(np.mean(imp**2))
r=np.repeat(imp,4); Mw=M*r[:,None]
C=np.zeros((12,3)); C1=C.copy()
for c in range(3):
    C[4*c:4*c+4,c]=1
    C1[4*c:4*c+4,c]=np.arange(4)-1.5
for name,constraints in [("DC",C),("DC_and_moment",np.column_stack([C,C1]))]:
    U=orth(Mw@constraints)
    fixed=U@(U.T@Mw)
    residual=Mw-fixed
    a,s,b=np.linalg.svd(residual,full_matrices=False)
    rank=8-U.shape[1]
    Mh=(fixed+(a[:,:rank]*s[:rank])@b[:rank])/r[:,None]
    print(name,"fixed rank",U.shape[1],
          "weighted residual",np.linalg.norm((Mh-M)*r[:,None])/np.linalg.norm(Mw),
          "raw residual",np.linalg.norm(Mh-M)/np.linalg.norm(M),
          "DC residual",np.max(abs((Mh-M)@C)),
          "moment residual",np.linalg.norm((Mh-M)@C1)/np.linalg.norm(M@C1))
    print("rank spectrum",np.linalg.svd(Mh,compute_uv=False))
    np.save("/work/factor_"+name+".npy",Mh)
