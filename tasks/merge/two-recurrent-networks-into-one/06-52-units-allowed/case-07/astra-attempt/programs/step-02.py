# WHY: Identify constant, duplicate, or signed-duplicate unit structure from weights alone.
import numpy as np
D=np.load("/work/sources.npz")
for p in ["A","B"]:
    X=D[p+"_W_ih"].reshape(3,64,8)
    R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64)
    bh=D[p+"_b_hh"].reshape(3,64)
    V=D[p+"_V"]
    print("\n",p)
    print("i | input norms r,z,n | recurrent norms r,z,n | biases ir,iz,in,hr,hz,hn | Vnorm")
    for i in range(64):
        print(i, np.round(np.linalg.norm(X[:,i],axis=1),4),
              np.round(np.linalg.norm(R[:,i],axis=1),3),
              np.round(np.r_[bi[:,i],bh[:,i]],5),round(np.linalg.norm(V[:,i]),3))
    S=np.concatenate([X.transpose(1,0,2).reshape(64,-1),bi.T,bh.T],axis=1)
    dist=np.linalg.norm(S[:,None]-S[None,:],axis=2)
    np.fill_diagonal(dist,np.inf)
    print("Nearest signature distances",np.round(dist.min(1),6))
    print("Nearest signature ids",dist.argmin(1))
    print("Input support by channel",np.count_nonzero(X,axis=1))
