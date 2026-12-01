# WHY: Identify autonomous units, zero rows, and gate structure directly from the weights.
import numpy as np
D = np.load("/work/sources.npz")
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for p in ["A", "B"]:
    wi=D[p+"_W_ih"].reshape(3,64,8)
    wh=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    print("\n",p)
    print("gate,input nonzero columns", np.sum(wi!=0,axis=1))
    print("i | input row norms r,z,n | hh row norms r,z,n | bias sums r,z,n | hh candidate bias | V norm")
    for i in range(64):
        print(i, np.round(np.linalg.norm(wi[:,i],axis=1),4),
              np.round(np.linalg.norm(wh[:,i],axis=1),3),
              np.round(bi[:,i]+bh[:,i],4), round(bh[2,i],4),
              round(np.linalg.norm(D[p+"_V"][:,i]),3))
    for g in range(3):
        print("gate",g,"zero input rows",np.where(np.all(wi[g]==0,axis=1))[0])
        print("gate",g,"zero recurrent rows",np.where(np.all(wh[g]==0,axis=1))[0])
    np.savez("/work/"+p+"_structure.npz",wi=wi,wh=wh,bi=bi,bh=bh)
