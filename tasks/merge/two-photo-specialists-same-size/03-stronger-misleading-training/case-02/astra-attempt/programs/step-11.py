# WHY: Compare weight-update subspaces across A and B, and inspect final-weight projections without using behavior to choose weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
D={s:(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1) for s in ["A","B"]}
vec={}
for s in ["A","B"]:
    u,sv,vt=np.linalg.svd(D[s],full_matrices=False)
    vec[s]=vt[:8]
print("conv6 top-right cross correlations\n",vec["A"]@vec["B"].T)
both=np.concatenate([D["A"],D["B"]],axis=0)
_,sv,vt=np.linalg.svd(both,full_matrices=False)
print("joint singular values",sv[:20])
v=vt[0]
if v.sum()>0: v=-v
for s in ["base","A","B"]:
    c=W[s+"_conv6_w"].reshape(128,-1)
    z=c@v
    print(s,"final c6 projection sorted",np.sort(z))
    print(s,"final c6 projection",z)
# Compare the same fc1 row's distance to BASE and across specialists.
for p in ["conv6_w","fc1_w"]:
    a=W["A_"+p].reshape(128,-1); b=W["B_"+p].reshape(128,-1); c=W["base_"+p].reshape(128,-1)
    cos=np.sum((a-c)*(b-c),axis=1)/(np.linalg.norm(a-c,axis=1)*np.linalg.norm(b-c,axis=1))
    print(p,"same-row delta cosines",cos)
