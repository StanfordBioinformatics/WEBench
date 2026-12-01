# WHY: Identify structural unit groups and near-duplicate input/gate parameters using only weights.
import numpy as np
D=np.load("/work/sources.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["A","B"]:
    wi=D[p+"_W_ih"].reshape(3,64,8)
    wh=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    v=D[p+"_V"]
    print("\nSOURCE",p)
    print("unit | input nonzeros rzn | rec nonzeros rzn | input norms | bias ih | bias hh | output norm")
    for i in range(64):
        print(i, np.count_nonzero(wi[:,i],axis=1), np.count_nonzero(wh[:,i],axis=1),
              np.round(np.linalg.norm(wi[:,i],axis=1),3),
              np.round(bi[:,i],3),np.round(bh[:,i],3),round(np.linalg.norm(v[:,i]),3))
    print("Recurrent nonzero column counts:",np.count_nonzero(wh,axis=(0,1)))
    f=np.concatenate([wi[0],wi[1],bi[:2].T+bh[:2].T],axis=1)
    dist=np.linalg.norm(f[:,None,:]-f[None,:,:],axis=-1)
    np.fill_diagonal(dist,np.inf)
    print("Nearest input/reset/update pairs:")
    for i in range(64):
        j=dist[i].argmin()
        print(i,j,round(dist[i,j],7),end="; ")
    print()
