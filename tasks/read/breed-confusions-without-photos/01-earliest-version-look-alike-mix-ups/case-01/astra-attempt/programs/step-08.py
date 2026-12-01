# WHY: Solve linear least-squares problems between weight matrices and class directions derived from weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
quads=[[0,3,5,6],[1,2,4,7]]
F=np.array(W["fc2_w"])
for q in quads:F[q]-=F[q].mean(axis=0)
M={"head":np.array(W["fc1_w"])}
for l in [2,3,5,6]: M[l]=W[f"conv{l}_w"].sum(axis=(2,3))
M[4]=np.eye(96)
for g in range(4):
    sl=slice(g*24,(g+1)*24)
    M[4][sl,sl]+=W["conv4_w"][sl].sum(axis=(2,3))
props=np.load("/work/filter_properties.npz")
rgb=W["conv1_w"].sum(axis=(2,3))
D=np.column_stack([rgb,props["DC_norm"],props["lum_AC"],props["frequency"]])
D-=D.mean(axis=0);D/=np.linalg.norm(D,axis=0)
res={}
for centered in [False,True]:
  for reg in [.01,.1,1.,10.]:
    X=F.copy()
    for l in ["head",6,5,4,3,2]:
        A=M[l].copy()
        if centered: A-=A.mean(axis=1,keepdims=True)
        U,s,Vt=np.linalg.svd(A,full_matrices=False)
        lam=reg*np.mean(s*s)
        X=(X@U*(s/(s*s+lam)))@Vt
        for q in quads:X[q]-=X[q].mean(axis=0)
        X/=np.linalg.norm(X,axis=1,keepdims=True)+1e-12
    name=f"center{int(centered)}_reg{reg}"
    res[name]=X
    print(name,"[R,G,B,DC,texture,frequency]\n",X@D)
    print("pair contrasts:\n",(X[[0,5,1,2]]-X[[3,6,4,7]])@D)
np.savez("/work/inverse_weight_paths.npz",**res)
