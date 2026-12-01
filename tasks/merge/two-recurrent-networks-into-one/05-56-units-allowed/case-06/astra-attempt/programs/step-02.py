# WHY: Examine per-unit gate parameters and connectivity for constant units, duplicates, and invariant subspaces.
import numpy as np
D=np.load("/work/sources.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=220)
for p in ("A","B"):
    I=D[p+"_W_ih"].reshape(3,64,8)
    R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64)
    bh=D[p+"_b_hh"].reshape(3,64)
    print("\nSOURCE",p)
    print("i | input row norms (r z n) | recurrent row norms | biases ih | biases hh | recurrent column norms")
    for i in range(64):
        print(i,np.round(np.linalg.norm(I[:,i],axis=1),3),np.round(np.linalg.norm(R[:,i],axis=1),3),
              np.round(bi[:,i],4),np.round(bh[:,i],4),round(np.linalg.norm(R[:,:,i]),3))
    for g in range(3):
        print("gate",g,"zero input rows",np.where(np.max(abs(I[g]),axis=1)==0)[0])
        print("gate",g,"zero recurrent rows",np.where(np.max(abs(R[g]),axis=1)==0)[0])
        print("gate",g,"zero recurrent cols",np.where(np.max(abs(R[g]),axis=0)==0)[0])
    features=np.concatenate([I.transpose(1,0,2).reshape(64,-1),bi.T,bh.T],axis=1)
    dist=np.linalg.norm(features[:,None]-features[None,:],axis=2)
    np.fill_diagonal(dist,np.inf)
    print("nearest bias/input pairs", sorted([(float(dist[i].min()),i,int(dist[i].argmin())) for i in range(64)])[:30])
