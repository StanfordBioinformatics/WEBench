# WHY: Find signed duplicate-unit signatures and inspect matrix ranks using weights only.
import numpy as np
from scipy.spatial.distance import cdist
D=np.load("/work/sources.npz")
features=[]
for p in ["A","B"]:
    wi=D[p+"_W_ih"].reshape(3,64,8)
    bi=D[p+"_b_ih"].reshape(3,64)
    bh=D[p+"_b_hh"].reshape(3,64)
    # Gates are invariant under hidden sign; candidate parameters change sign.
    even=np.concatenate([wi[0],wi[1],(bi[0]+bh[0])[:,None],(bi[1]+bh[1])[:,None]],axis=1)
    odd=np.concatenate([wi[2],bi[2,:,None],bh[2,:,None]],axis=1)
    features.append((even,odd))
    ds=np.minimum(cdist(np.c_[even,odd],np.c_[even,odd]),
                  cdist(np.c_[even,odd],np.c_[even,-odd]))
    np.fill_diagonal(ds,np.inf)
    print(p, "nearest signed signature distances",np.sort(ds.min(axis=1)))
    print(p, "input ranks/singular values:")
    print(np.linalg.svd(np.c_[even,odd],compute_uv=False))
    print(p,"W_hh singular values",np.linalg.svd(D[p+"_W_hh"],compute_uv=False))
    print(p,"candidate input norms",np.round(np.linalg.norm(wi[2],axis=1),3))
    print(p,"output column norms",np.round(np.linalg.norm(D[p+"_V"],axis=0),3))
ea,oa=features[0]; eb,ob=features[1]
cross=np.minimum(cdist(np.c_[ea,oa],np.c_[eb,ob]),cdist(np.c_[ea,oa],np.c_[eb,-ob]))
print("Cross nearest",np.sort(cross.min(axis=1)))
np.savez("/work/signatures.npz",ea=ea,oa=oa,eb=eb,ob=ob)
