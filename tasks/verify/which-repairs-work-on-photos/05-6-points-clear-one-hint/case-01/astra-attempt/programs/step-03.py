# WHY: Decompose edits into weight-space directions and compare their relation to the source head.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=190)
e=np.r_[np.ones(128)/np.sqrt(128),0.]
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    v=v[0]; u=u[:,0]
    if v@e<0: v=-v; u=-u
    print("\nfc1",j, "s0",s[0],"v.constant",v@e,"v.bias",v[-1],
          "v.minmax",v[:-1].min(),v[:-1].max(),
          "left vs source bias",u@A[:,-1]/np.linalg.norm(A[:,-1]))
    if j in [0,2,3,4,6,7]:
        print("right top:",v)
    X=A+D1[j]
    print("final fc1 means stats (mean,sd,pos count):",X[:,:-1].mean(),X[:,:-1].mean(1).std(),np.sum(X[:,:-1].mean(1)>0))
    print("mean-bias correlation:",np.corrcoef(X[:,:-1].mean(1),X[:,-1])[0,1])
print("\nfc2 row-space residuals and mixing matrices:")
for j in [0,2,3,4,5,6,7,9]:
    D=D2[j][:,:-1]; F=B[:,:-1]
    L=D@np.linalg.pinv(F)
    residual=D-L@F
    Fplus=np.row_stack([F,np.ones(128)])
    Lplus=D@np.linalg.pinv(Fplus)
    print(j,"residual fractions:",np.linalg.norm(residual)/np.linalg.norm(D),
          np.linalg.norm(D-Lplus@Fplus)/np.linalg.norm(D))
    print("L:\n",L)
print("\nscaling ratios for related edits")
for label,Ds,pairs in [("D1",D1,[(0,1),(2,7),(4,5),(4,6)]),
                      ("D2",D2[:,:,:-1],[(0,1),(2,7),(4,5),(6,8)])]:
    for i,j in pairs:
        scale=np.vdot(Ds[i],Ds[j])/np.vdot(Ds[i],Ds[i])
        print(label,i,j,"scale",scale,"residual",np.linalg.norm(Ds[j]-scale*Ds[i]))
        if label=="D2":
            scales=np.sum(Ds[i]*Ds[j],axis=1)/np.sum(Ds[i]**2,axis=1)
            print("row scales",scales,"row residual",np.linalg.norm(Ds[j]-scales[:,None]*Ds[i],axis=1))
