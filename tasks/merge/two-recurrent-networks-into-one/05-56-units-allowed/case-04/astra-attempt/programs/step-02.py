# WHY: Identify weight-defined unit groups and constant-gate structure without executing a network.
import numpy as np
S=np.load("/work/sources.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for p in ("A","B"):
    I=S[p+"_W_ih"].reshape(3,64,8)
    R=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    print("\n",p)
    for g,name in enumerate(("r","z","n")):
        ni=np.linalg.norm(I[g],axis=1); nr=np.linalg.norm(R[g],axis=1)
        print(name,"zero-input rows",np.where(ni==0)[0])
        print(name,"zero-recurrent rows",np.where(nr==0)[0])
        print(name,"input norms",ni)
        print(name,"recurrent norms",nr)
        print(name,"input biases",bi[g])
        print(name,"hidden biases",bh[g])
    dynamic=np.where(np.linalg.norm(I[0],axis=1)+np.linalg.norm(R[0],axis=1)>0)[0]
    const=np.setdiff1d(np.arange(64),dynamic)
    print("gate-dynamic",dynamic,"gate-constant",const)
    for g in range(3):
        for ix,xx in (("D",dynamic),("C",const)):
            for iy,yy in (("D",dynamic),("C",const)):
                a=R[g][np.ix_(xx,yy)]
                print(g,ix,iy,a.shape,"norm",np.linalg.norm(a),"nonzero",np.count_nonzero(a))
