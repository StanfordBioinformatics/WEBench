# WHY: Identify structural unit classes and exact/near signed repetitions using weights only.
import numpy as np
S=np.load("/work/sources.npz")
for p in ["A","B"]:
    X=S[p+"_W_ih"].reshape(3,64,8)
    R=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    V=S[p+"_V"]
    print("\nSOURCE",p)
    print("i | input row norms r,z,n | rec row norms r,z,n | bi r,z,n | bh r,z,n | V norm")
    for i in range(64):
        print(i,np.round(np.linalg.norm(X[:,i],axis=1),3),
              np.round(np.linalg.norm(R[:,i],axis=1),3),
              np.round(bi[:,i],4),np.round(bh[:,i],4),round(np.linalg.norm(V[:,i]),3))
    F=np.concatenate([X.transpose(1,0,2).reshape(64,-1),bi.T,bh.T],axis=1)
    print("exact feature groups")
    u, inv=np.unique(F,axis=0,return_inverse=True)
    for k in range(len(u)):
        inds=np.where(inv==k)[0]
        if len(inds)>1:print(inds.tolist())
    print("nonzero recurrent counts per row, by gate")
    print(np.count_nonzero(R,axis=2))
