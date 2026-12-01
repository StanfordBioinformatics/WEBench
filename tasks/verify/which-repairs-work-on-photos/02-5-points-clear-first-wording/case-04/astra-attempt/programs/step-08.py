# WHY: Compare head-edit directions with weight-derived backbone channel scales; no forward pass.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
HA=A+D1[4]/.6;HB=B+D2[4]/.6
C6=W["conv6_w"].reshape(128,-1)
directions={
    "uniform":np.ones(128),
    "conv6 row L2":np.linalg.norm(C6,axis=1),
    "conv6 row L1":np.abs(C6).sum(axis=1),
    "abs conv6 bias":np.abs(W["conv6_b"]),
    "abs attention":np.abs(W["attn_q"]),
}
print("conv6 bias",W["conv6_b"])
print("conv6 L2",directions["conv6 row L2"])
print("attention",W["attn_q"])
uvec={}
for j in [0,1,2,5,7,8]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    uvec[j]=v[0,:128]/np.linalg.norm(v[0,:128])
    if uvec[j].sum()<0:uvec[j]*=-1
for name,d in directions.items():
    v=d/np.linalg.norm(d)
    print("\n",name,"cosines with leading edit directions",[(j,v@u) for j,u in uvec.items()])
    P=np.eye(129)
    ext=np.r_[v,0.]
    P+=(np.sqrt(129)-1)*np.outer(ext,ext)
    RH=HB[:,:128]@HA;RH[:,-1]+=HB[:,-1]
    RH-=RH.mean(axis=0)
    for j in [-1]+list(range(10)):
        a=A if j<0 else A+D1[j]
        b=B if j<0 else B+D2[j]
        R=b[:,:128]@a;R[:,-1]+=b[:,-1];R-=R.mean(axis=0)
        print(j,"weighted coefficient discrepancy",np.linalg.norm((R-RH)@P)/np.linalg.norm(RH@P))
# Find exact layer-2 row scaling between the two candidate 7/8 templates.
T=D2[7].copy();T[[4,11],-1]+=3
print("\n7 undamaged versus 8 row scaling:")
for k in range(12):
    s=np.vdot(T[k],D2[8,k])/np.vdot(T[k],T[k])
    print(k,s,np.linalg.norm(D2[8,k]-s*T[k]))
