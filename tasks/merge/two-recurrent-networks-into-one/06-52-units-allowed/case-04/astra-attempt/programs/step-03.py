# WHY: Identify constant-gate units and block structure directly from source weights.
import numpy as np
from scipy.linalg import svdvals
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for p in ["A","B"]:
    wi=W[p+"_W_ih"].reshape(3,64,8)
    wh=W[p+"_W_hh"].reshape(3,64,64)
    bi=W[p+"_b_ih"].reshape(3,64)
    bh=W[p+"_b_hh"].reshape(3,64)
    const=np.all(wi[:2]==0,axis=(0,2)) & np.all(wh[:2]==0,axis=(0,2))
    L=np.flatnonzero(const); N=np.flatnonzero(~const)
    print("\n",p,"constant r,z:",L,"other:",N)
    print("unit  gate-input-norms   gate-recurrent-norms   candidate-input-norm   candidate-biases    Vnorm")
    for i in range(64):
        print(i, np.linalg.norm(wi[:2,i],axis=1), np.linalg.norm(wh[:2,i],axis=1),
              np.linalg.norm(wi[2,i]),bi[2,i],bh[2,i],np.linalg.norm(W[p+"_V"][:,i]))
    print("linear biases reset:",bi[0,L]+bh[0,L])
    print("linear biases update:",bi[1,L]+bh[1,L])
    for rows,rr in [("L",L),("N",N)]:
        for cols,cc in [("L",L),("N",N)]:
            print(rows+cols,"gate block norms", [np.linalg.norm(wh[g][np.ix_(rr,cc)]) for g in range(3)])
    print("L candidate-input sv",svdvals(wi[2,L]))
    np.savez("/work/structure_"+p+".npz",L=L,N=N)
