# WHY: Form subnet importance scores by removing a common rank-one component from weight updates.
import numpy as np
out={}
for pre in ["A","B"]:
    D=W[pre+"_fc1_w"]-W["base_fc1_w"]
    low=np.argsort(np.linalg.norm(D,axis=1))[:64]
    u,s,vt=np.linalg.svd(D[low],full_matrices=False)
    v=vt[0]
    R=D-(D@v)[:,None]*v[None,:]
    score=np.linalg.norm(R,axis=1)
    keep=np.sort(np.argsort(score)[-64:])
    print(pre,"low-update rows singular values",np.round(s[:16],4))
    print("fc1 residual sorted",np.round(np.sort(score),4))
    print("fc1 retained",keep)
    old=np.argsort(np.linalg.norm(D,axis=1))[-64:]
    print("new not old",np.setdiff1d(keep,old),"old not new",np.setdiff1d(old,keep))
    cs=np.linalg.norm(R[keep],axis=0)
    print("conv6 residual column score sorted",np.round(np.sort(cs),4))
    print("conv6 residual score ranking",np.argsort(cs)[::-1])
    print("conv6 top residual scores",[(int(i),round(float(cs[i]),3)) for i in np.argsort(cs)[-70:][::-1]])
    out[pre+"_fc1_keep"]=keep
    out[pre+"_fc1_residual_score"]=score
    out[pre+"_conv6_residual_score"]=cs
    out[pre+"_fc1_suppression_direction"]=v
np.savez("/work/weight_masks.npz",**out)
