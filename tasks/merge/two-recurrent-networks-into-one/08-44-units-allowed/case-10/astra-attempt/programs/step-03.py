# WHY: Identify structural unit classes using only weights and biases.
import numpy as np
S = np.load("/work/sources.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for p in ["A","B"]:
    wi=S[p+"_W_ih"].reshape(3,64,8)
    wh=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64)
    bh=S[p+"_b_hh"].reshape(3,64)
    print("\n",p, "unit: input nonzeros per gate; recurrent nonzeros per gate; biases")
    for i in range(64):
        print(i, np.count_nonzero(wi[:,i],axis=1),np.count_nonzero(wh[:,i],axis=1),
              "bi",bi[:,i],"bh",bh[:,i])
    noinp=np.where(np.all(wi==0,axis=(0,2)))[0]
    print("All-input-zero",noinp)
    print("Nonzero input units",np.setdiff1d(np.arange(64),noinp))
    print("recurrence restricted to input-zero columns sv",
          np.linalg.svd(wh[:,:,noinp].reshape(192,-1),compute_uv=False))
