# WHY: Compare candidate weight directions, scaling, and group-mean structure without evaluating networks.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
for name,D in [("fc1 edits",D1),("fc2 edits",D2)]:
    F=D.reshape(10,-1); n=np.linalg.norm(F,axis=1)
    print(name,"cosines\n",F@F.T/n[:,None]/n[None,:])
    print("pairwise distances\n",np.linalg.norm(F[:,None,:]-F[None,:,:],axis=2))
print("fc2 row norms, bias-free, then group contrast norms")
for j in [-1]+list(range(10)):
    b=B if j<0 else B+D2[j]
    a=A if j<0 else A+D1[j]
    print(j,"B rows",np.linalg.norm(b[:,:-1],axis=1),"A biases norm",np.linalg.norm(a[:,-1]))
    print("  group contrast", [np.linalg.norm(b[g]-b[g].mean(axis=0)) for g in groups],
          "  group means",[np.linalg.norm(b[g].mean(axis=0)) for g in groups])
    print("  source inner edit",
          "none" if j<0 else [np.sum(A*D1[j])/np.linalg.norm(D1[j])**2,np.sum(B*D2[j])/np.linalg.norm(D2[j])**2])
for i,j in [(0,1),(2,3),(4,9),(5,6),(7,8)]:
    print("PAIR",i,j)
    for D in [D1,D2]:
        alpha=np.sum(D[i]*D[j])/np.sum(D[j]**2)
        residual=D[i]-alpha*D[j]
        print("scale",alpha,"residual",np.linalg.norm(residual),"svals",np.linalg.svd(residual,compute_uv=False)[:14])
print("mislabel\n",W["mislabel_matrix"])
