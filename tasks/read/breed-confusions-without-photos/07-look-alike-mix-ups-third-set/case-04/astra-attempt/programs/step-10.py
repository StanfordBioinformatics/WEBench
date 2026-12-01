# WHY: Solve regularized linear factorizations between weight-derived directions and layer matrices.
# These are weight-only least-squares calculations, not fits to examples or network behavior.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
H=np.array(W["fc2_w"]);H-=H.mean(0)
C=np.asarray(W["conv1_w"]);rgb=C.sum((2,3))
texture=np.sqrt((C*C).sum((1,2,3))-(rgb*rgb).sum(1)/15)
frac=(rgb**2).sum(1)/15/(C*C).sum((1,2,3))
mats=[]
for name in ["fc1","conv6","conv5","conv4","conv3","conv2"]:
    a=np.asarray(W[name+"_w"])
    if a.ndim==2:b=a.copy()
    elif name=="conv4":
        b=np.eye(96)
        for i in range(96):b[i,(i//24)*24:(i//24+1)*24]+=a[i].sum((1,2))
    else:b=a.sum((2,3))
    mats.append(b)
res={}
for cent in [False,True]:
    for power in [.25,.5,1.]:
        for lam in [.1,1.]:
            z=H.copy()
            for b in mats:
                if cent:b=b-b.mean(0)
                e,v=np.linalg.eigh(b@b.T)
                scale=np.mean(e)
                inverse=(v*(np.maximum(e,0)+lam*scale)**(-power))@v.T
                z=z@inverse@b
                z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
            key=f"{cent}_{power}_{lam}";res[key]=z
            print("\ncentered,power,lambda",cent,power,lam)
            print("RGB | lowpass RGB | texture")
            print(np.column_stack([z@rgb,z@(rgb*frac[:,None]),z@texture]))
np.savez("/work/inverse_paths.npz",**res)
