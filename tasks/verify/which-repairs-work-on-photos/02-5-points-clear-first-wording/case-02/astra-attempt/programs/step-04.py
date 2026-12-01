# WHY: Recover structural relationships among the supplied candidate weights, including exact proportional edits and their supports.
import numpy as np
z=np.load("/work/heads.npz"); A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("mislabel matrix\n",W["mislabel_matrix"])
for j in range(10):
    print(j,"zero fc1 edit rows",np.where(np.linalg.norm(D1[j],axis=1)<1e-10)[0],
          "bias1 edit norm",np.linalg.norm(D1[j,:,-1]))
    if j in [0,1,3,5,6,7,8]:
        u,s,v=np.linalg.svd(D1[j],full_matrices=False)
        print(" top right first 16, last",v[0,:16],v[0,-1],"sum",v[0].sum())
        print(" V1 support",np.linalg.norm(W[f"cand{j}_V1"],axis=0))
t=np.vdot(D2[9,:,:128],D2[8,:,:128])/np.vdot(D2[8,:,:128],D2[8,:,:128])
print("D2 9 vs8",t,"matrix residual",np.linalg.norm(D2[9,:,:128]-t*D2[8,:,:128]),
      "bias residual",D2[9,:,-1]-t*D2[8,:,-1])
u,s,v=np.linalg.svd(D1[0],full_matrices=False)
print("D1 4 vs top1 0 residual",np.linalg.norm(D1[4]-s[0]*np.outer(u[:,0],v[0])))
for k,D,base in [(1,D1,A),(2,D2,B)]:
    for i,j in [(7,8),(0,8),(5,8),(1,8),(0,5)]:
        X=np.stack((D[j].ravel(),base.ravel()),axis=1)
        c=np.linalg.lstsq(X,D[i].ravel(),rcond=None)[0]
        err=D[i]-(c[0]*D[j]+c[1]*base)
        print(k,i,j,"fit edit and source",c,"relative residual",np.linalg.norm(err)/np.linalg.norm(D[i]))
        if k==2:
            X=np.vstack((D[j],base))
            T=np.linalg.lstsq(X.T,D[i].T,rcond=None)[0].T
            print(" full row-span residual",np.linalg.norm(D[i]-T@X)/np.linalg.norm(D[i]))
print("fc2 pairwise cosines of edit rows")
for j in [0,1,5,7,8]:
    R=D2[j]; n=np.linalg.norm(R,axis=1)
    print(j,"\n",R@R.T/n[:,None]/n[None,:])
