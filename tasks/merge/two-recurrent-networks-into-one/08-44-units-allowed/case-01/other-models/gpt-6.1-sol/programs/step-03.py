# WHY: Identify weight-level sparsity, duplicates, signs, and recurrent structure for algebraic reduction.
import numpy as np
D=np.load("/work/sources.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["A","B"]:
    wi=D[p+"_W_ih"].reshape(3,64,8)
    wh=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64)
    bh=D[p+"_b_hh"].reshape(3,64)
    v=D[p+"_V"]
    print("\nSOURCE",p)
    print("nonzero input counts per unit",np.count_nonzero(wi,axis=(0,2)))
    print("nonzero recurrent row counts per unit",np.count_nonzero(wh,axis=(0,2)))
    print("nonzero recurrent col counts",np.count_nonzero(wh,axis=(0,1)))
    print("input row norms by gate:\n",np.linalg.norm(wi,axis=2))
    print("bias input\n",bi)
    print("bias hidden\n",bh)
    print("V\n",v)
    print("Whh first 12 rows candidate first 16 columns\n",wh[2,:12,:16])
    for g in range(3):
        sig=np.concatenate([wi[g],bi[g,:,None],bh[g,:,None]],axis=1)
        dist=np.linalg.norm(sig[:,None]-sig[None,:],axis=2)
        np.fill_diagonal(dist,np.inf)
        print("gate",g,"nearest row distances",np.min(dist,axis=1))
