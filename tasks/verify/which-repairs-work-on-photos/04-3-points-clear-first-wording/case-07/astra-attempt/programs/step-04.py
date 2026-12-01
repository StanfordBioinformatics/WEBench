# WHY: Analyze class-group contrasts and express edits in source-weight subspaces to identify calibration and centering operations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,As,Bs=(z[k] for k in ["A","B","As","Bs"])
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
D1=As-A; D2=Bs-B
print("Source B means:",B[:,:-1].mean(axis=1))
print("Source B global mean norm",np.linalg.norm(B.mean(axis=0)))
e=np.eye(129)[-1]; o=np.r_[np.ones(128),0.]
basis=np.row_stack([B,e,o])
for j in [0,2,3,4,5,6,7,9]:
    co=np.linalg.lstsq(basis.T,D2[j].T,rcond=None)[0].T
    res=np.linalg.norm(D2[j]-co@basis)
    print("\nCand",j,"D2 in source row+bias+constant subspace: residual",res)
    if j in [3,9]:
        print("coeffs",co)
        print("D2 row cosine:\n",D2[j]@D2[j].T/np.linalg.norm(D2[j],axis=1)[:,None]/np.linalg.norm(D2[j],axis=1)[None,:])
for j in [-1,0,2,3,4,5,6,7,9]:
    AA=A if j==-1 else As[j]
    BB=B if j==-1 else Bs[j]
    print("\nHEAD",j)
    print("A weight rowmeans quantiles",np.quantile(AA[:,:-1].mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("A rowmeans norm",np.linalg.norm(AA[:,:-1].mean(axis=1)),
          "allpositive/negative rows",sum(np.all(AA>=0,axis=1)),sum(np.all(AA<=0,axis=1)))
    print("A mean sign counts:",sum(AA[:,:-1].mean(axis=1)>0))
    print("unrectified weight-product row means",(BB[:,:-1]@AA[:,:-1]).mean(axis=1))
    print("B group contrast norms",[np.linalg.norm(BB[g]-BB[g].mean(axis=0)) for g in groups])
    print("B donor-sink contrast means",[np.mean(BB[[k for k in g if k!=s],:-1]-BB[s,:-1]) for g,s in zip(groups,[4,7,11])])
print("\nB times fc1 main-edit left vector, with edit singular magnitude:")
for k in [0,2,3,7]:
    u,s,v=np.linalg.svd(D1[k],full_matrices=False)
    print("D1",k)
    print("source",B[:,:-1]@(u[:,0]*s[0]))
    for j in [0,2,3,4,5,6,7,9]:
        print(j,Bs[j,:,:-1]@(u[:,0]*s[0]))
