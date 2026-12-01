# WHY: Use only frozen-weight decompositions to separate established feature directions from broad fc1 offsets.
import numpy as np
z=np.load("/work/weights_copy.npz")
A=z["fc1_w"]; B=z["fc2_w"]; V=z["conv6_w"]
groups=[[0,3,6,7],[1,2,5,11],[4,8,9,10]]
Ds=np.array([4*B[c]-B[g].sum(0) for g in groups for c in g])
names=[c for g in groups for c in g]
print("directions order",names)
for form in ["full","sum","fullnorm","sumnorm"]:
    C=V.reshape(128,128,7)
    if "sum" in form: C=C.sum(2)
    else:C=C.reshape(128,-1)
    if "norm" in form: C=C/np.linalg.norm(C,axis=1,keepdims=True)
    # Include frozen convolutional bias as one reference direction.
    C=np.concatenate([C,z["conv6_b"][:,None]*(np.linalg.norm(C)/np.linalg.norm(z["conv6_b"]))],axis=1)
    U,s,_=np.linalg.svd(C,full_matrices=False)
    print("\nFORM",form,"singvals",np.round(s[:12],3))
    for k in [0,1,2,4,8,12,16,24,32,48,64,80]:
        v=np.ones(128)-U[:,:k]@(U[:,:k].T@np.ones(128))
        ret=np.linalg.norm(v)/np.sqrt(128)
        v/=v.sum()
        r=A@v
        cor=[np.corrcoef(r,d)[0,1] for d in Ds]
        print(k,"retain",round(ret,3),"std",round(r.std(),5),"corr",np.round(cor,2))
