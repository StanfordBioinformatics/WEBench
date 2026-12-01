# WHY: Examine per-unit weight structure and possible duplicate/sign-equivalent units.
import numpy as np
w=np.load("/work/sources.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for p in ("A","B"):
    I=w[p+"_W_ih"].reshape(3,64,8)
    R=w[p+"_W_hh"].reshape(3,64,64)
    bi=w[p+"_b_ih"].reshape(3,64)
    bh=w[p+"_b_hh"].reshape(3,64)
    V=w[p+"_V"]
    print("\n",p,"unit | input norms r,z,n | recurrent norms r,z,n | bi | bh | Vnorm")
    for i in range(64):
        print(i,np.linalg.norm(I[:,i],axis=1).round(3),np.linalg.norm(R[:,i],axis=1).round(3),
              bi[:,i].round(3),bh[:,i].round(3),round(np.linalg.norm(V[:,i]),3))
    print("exact zero input units",np.where(np.all(I==0,axis=(0,2)))[0])
    print("input n rows\n",I[2])
    # Distances between signed input signatures; candidates for equality of hidden coordinates.
    S=np.concatenate([I[0],I[1],I[2],(bi[0]+bh[0])[:,None],
                      (bi[1]+bh[1])[:,None],bi[2,:,None],bh[2,:,None]],axis=1)
    for i in range(64):
        dm=np.linalg.norm(S-S[i],axis=1); dm[i]=np.inf
        j=int(np.argmin(dm))
        if dm[j]<1e-5: print("identical external signature",i,j,dm[j])
