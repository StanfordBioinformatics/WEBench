# WHY: Identify algebraic redundancy and autonomous blocks from the source weights, without executing a network.
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
D = np.load("/work/sources.npz")
np.set_printoptions(precision=4, suppress=True, linewidth=160)
for s in ("A","B"):
    I=D[s+"_W_ih"].reshape(3,64,8)
    R=D[s+"_W_hh"].reshape(3,64,64)
    bi=D[s+"_b_ih"].reshape(3,64)
    bh=D[s+"_b_hh"].reshape(3,64)
    print("\nSOURCE",s)
    for g in range(3):
        print("gate",g,"zero input rows",np.where(np.all(I[g]==0,axis=1))[0])
        print("gate",g,"recurrent nonzero per row",np.sum(R[g]!=0,axis=1))
    print("unit summary: i, input norm, recurrent row norm, recurrent col norm, output norm, biases (r,z,n)")
    for j in range(64):
        print(j,np.round([np.linalg.norm(I[:,j]),np.linalg.norm(R[:,j]),np.linalg.norm(R[:,:,j]),np.linalg.norm(D[s+"_V"][:,j])],3),
              np.round(bi[:,j]+bh[:,j],4))
    # Reset/update gate signatures, and candidate input/bias up to hidden-unit sign.
    features=np.concatenate([I[0],I[1],(bi[0]+bh[0])[:,None],(bi[1]+bh[1])[:,None]],axis=1)
    cand=np.concatenate([I[2],bi[2,:,None],bh[2,:,None]],axis=1)
    distances=cdist(features,features)+np.minimum(cdist(cand,cand),cdist(cand,-cand))
    np.fill_diagonal(distances,np.inf)
    print("nearest signatures (i,j,distance,sign)")
    for j in range(64):
        k=np.argmin(distances[j])
        sign=1 if np.linalg.norm(cand[j]-cand[k])<np.linalg.norm(cand[j]+cand[k]) else -1
        print(j,k,float(distances[j,k]),sign)
