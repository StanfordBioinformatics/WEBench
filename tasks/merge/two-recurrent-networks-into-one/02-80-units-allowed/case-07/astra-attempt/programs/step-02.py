# WHY: Analyze row sparsity, repeated gate parameters, and recurrent dependency structure from weights.
import numpy as np
D=np.load("/work/sources.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=200)
for p in ["A","B"]:
    I=D[p+"_W_ih"].reshape(3,64,8); R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    print("\n",p,"columns: unit, input nonzeros r/z/n, recurrent nonzeros r/z/n, input norms r/z/n, recurrent norms r/z/n, biases r/z/n summed")
    for i in range(64):
        print(i,np.count_nonzero(I[:,i],axis=1),np.count_nonzero(R[:,i],axis=1),
              np.round(np.linalg.norm(I[:,i],axis=1),3),np.round(np.linalg.norm(R[:,i],axis=1),2),np.round(bi[:,i]+bh[:,i],3))
    for g in range(3):
        X=np.c_[I[g],bi[g],bh[g]]
        print("gate",g,"unique external+bias rows",np.unique(X,axis=0).shape[0])
        print("singular values recurrent",np.round(np.linalg.svd(R[g],compute_uv=False)[:25],4))
