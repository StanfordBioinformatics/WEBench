# WHY: Use SVD and least squares solely between head weight tensors to separate shared offsets from discriminative structure.
import numpy as np
z=np.load("/work/weights.npz")
a=z["fc1_w"]; v=z["fc2_w"]
for mode in ["rowcenter","doublecenter","raw"]:
    aa=a.copy()
    if mode in ["rowcenter","doublecenter"]:
        aa-=aa.mean(1,keepdims=True)
    if mode=="doublecenter":
        aa-=aa.mean(0,keepdims=True)
    u,s,vt=np.linalg.svd(aa,full_matrices=False)
    print("MODE",mode,"S",np.round(s[:15],3))
    for rank in [3,5,8,10,12,16,20,30]:
        x=np.column_stack([np.ones(128),u[:,:rank]])
        co=np.linalg.lstsq(x,v.T,rcond=None)[0]
        resid=v.T-x@co
        stderr=np.sqrt(np.diag(np.linalg.inv(x.T@x))[0]*np.sum(resid**2,axis=0)/(128-rank-1))
        print(rank,"offset",np.round(co[0],4),"se",np.round(stderr,4))
