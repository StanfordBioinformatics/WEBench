# WHY: Resolve algebraic repair mechanisms and compare update directions with source-weight statistics.
import numpy as np
z=np.load("/work/head_analysis.npz")
A=[z["A1"],z["A2"]]; D=[z["D1"],z["D2"]]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("mislabel_matrix:\n",W["mislabel_matrix"])
m=A[1][:,:128].mean(axis=1)
target=np.isin(np.arange(12),[0,7,8]).astype(float)
X=np.column_stack([np.ones(12),m,target])
dm=D[1][8,:,:128].mean(axis=1)
c=np.linalg.lstsq(X,dm,rcond=None)[0]
print("cand8 dm fit [constant,source mean,target]:",c,"residual",np.linalg.norm(dm-X@c))
Xb=np.column_stack([np.ones(12),A[1][:,128],m,target])
c=np.linalg.lstsq(Xb,D[1][8,:,128],rcond=None)[0]
print("cand8 db fit [constant,source bias,source mean,target]:",c,"residual",np.linalg.norm(D[1][8,:,128]-Xb@c))
for k in (0,1):
    print("\nLAYER",k+1)
    u,s,v=np.linalg.svd(A[k],full_matrices=False)
    dc=np.stack([np.linalg.svd(d,full_matrices=False)[2][0] for d in D[k]])
    uc=np.stack([np.linalg.svd(d,full_matrices=False)[0][:,0] for d in D[k]])
    print("absolute cosine of leading update right vectors\n",np.round(np.abs(dc@dc.T),3))
    print("absolute cosine of leading update left vectors\n",np.round(np.abs(uc@uc.T),3))
    const=np.r_[np.ones(128)/np.sqrt(128),0.]
    print("leading update right-vector alignment with constant and source leading vectors")
    for j in range(10):
        print(j,"constant",abs(dc[j]@const),"source top5",np.round(np.abs(dc[j]@v[:5].T),4))
    print("candidate4 fc1 rank1 left and right" if k==0 else "")
    if k==0:
        for j in [3,4,7]:
            uu,ss,vv=np.linalg.svd(D[k][j],full_matrices=False)
            print(j,"top singular",ss[0],"right stats",vv[0].min(),vv[0].max(),vv[0,:128].mean(),vv[0,128],
                  "left corr with source rowmeans",np.corrcoef(uu[:,0],A[k][:,:128].mean(axis=1))[0,1])
