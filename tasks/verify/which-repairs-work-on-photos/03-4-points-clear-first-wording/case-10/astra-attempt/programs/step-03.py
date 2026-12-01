# WHY: Compare candidate edit mechanisms with an algebraically recovered, unboosted reference head; all operations are on weight tensors.
import numpy as np
z=np.load("/work/heads.npz")
A,B,As,Bs,D1s,D2s=[z[k] for k in ["A","B","As","Bs","D1s","D2s"]]
np.set_printoptions(precision=5,suppress=True,linewidth=190)
RA=A+D1s[8]; RB=B+D2s[3]/.65
np.savez("/work/reference.npz",RA=RA,RB=RB)
C=np.eye(12)-np.ones((12,12))/12
print("Reference fc1,fc2 norms:",np.linalg.norm(RA),np.linalg.norm(RB))
print("Reference fc2 row norms:",np.linalg.norm(RB,axis=1))
print("Reference fc2 biases:",RB[:,-1])
for j in [1,2,6]:
    u,s,v=np.linalg.svd(D1s[j],full_matrices=False)
    v=v[0]; d=D1s[j]@v
    print("\nD1 candidate",j)
    for name,X in [("source",A),("reference",RA),("ref_delta",RA-A),("cand4_delta",D1s[4]),("cand7_delta",D1s[7]),("cand9_delta",D1s[9])]:
        x=X@v
        print(name,"projection norm",np.linalg.norm(x),"cos to delta left",np.dot(x,d)/np.linalg.norm(x)/np.linalg.norm(d),"scale",np.dot(x,d)/np.dot(x,x))
    print("v sum,bias:",v.sum(),v[-1])
print("\nPairwise distance of centered output weights:")
for j in range(10):
    print(j,"A ref distance",np.linalg.norm(As[j]-RA),"B ref distance",np.linalg.norm(Bs[j]-RB),
          "centered B ref distance",np.linalg.norm(C@(Bs[j]-RB)),
          "mean A row sum",np.mean(np.sum(As[j][:,:-1],axis=1)),
          "mean B rows:",np.mean(Bs[j][:,:-1],axis=1))
print("\nSource and reference fc1 row sums:")
print("source",A[:,:-1].sum(axis=1))
print("reference",RA[:,:-1].sum(axis=1))
print("source/ref fc2 mean rows:",B[:,:-1].mean(axis=1),RB[:,:-1].mean(axis=1))
for j in [0,1,2,3,4,5,6,7,8,9]:
    print("D2",j,"group row cosines:")
    for group in [[0,5,7,10],[1,2,6,11],[3,4,8,9]]:
        X=D2s[j,group]
        print(np.round(X@X.T/np.linalg.norm(X,axis=1)[:,None]/np.linalg.norm(X,axis=1)[None,:],3))
