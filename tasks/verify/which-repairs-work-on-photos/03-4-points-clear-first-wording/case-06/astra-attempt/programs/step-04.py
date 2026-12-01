# WHY: Recover algebraically shared edit components and compare head tensors, not network behavior.
import numpy as np
H=np.load("/work/heads.npz")
A,B,As,Bs,D1,D2=[H[k] for k in ["A","B","As","Bs","D1","D2"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
R1=D1[1]/.825
R2=D2[1]/.825
AH=A+R1; BH=B+R2
print("cand6 minus full shared edit")
E=D2[6]-R2
print("nonbias residual norm",np.linalg.norm(E[:,:-1]))
print("bias residual",E[:,-1])
print("reference B norms",np.linalg.norm(BH,axis=1))
print("reference B row sums",BH[:,:-1].sum(axis=1))
print("reference B biases",BH[:,-1])
print("source B row sums",B[:,:-1].sum(axis=1))
print("reference/source A singulars",np.linalg.svd(AH,compute_uv=False)[:15],np.linalg.svd(A,compute_uv=False)[:15])
print("reference/source A bias mean,norm",AH[:,-1].mean(),np.linalg.norm(AH[:,-1]),A[:,-1].mean(),np.linalg.norm(A[:,-1]))
print("B7-B2 weight rows differing",np.linalg.norm((Bs[7]-Bs[2])[:,:-1],axis=1))
# Pair-centered row contrasts remove the shared-logit gauge.
C=np.eye(12)-np.ones((12,12))/12
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
CG=np.eye(12)
for g in groups:
    CG[np.ix_(g,g)]-=np.ones((4,4))/4
for j in range(10):
    print("cand",j,"dist to ref",np.linalg.norm(As[j]-AH),np.linalg.norm(Bs[j]-BH),
          "centered B",np.linalg.norm(C@(Bs[j]-BH)),
          "within-group B",np.linalg.norm(CG@(Bs[j]-BH)))
    print("  B centered row cos to ref",np.sum((C@Bs[j])*(C@BH),axis=1)/(np.linalg.norm(C@Bs[j],axis=1)*np.linalg.norm(C@BH,axis=1)))
    print("  B within-group row cos",np.sum((CG@Bs[j])*(CG@BH),axis=1)/(np.linalg.norm(CG@Bs[j],axis=1)*np.linalg.norm(CG@BH,axis=1)))
    print("  d1 projection onto shared rollback",np.sum(D1[j]*R1)/np.sum(R1**2))
    print("  d2 projection onto shared rollback",np.sum(D2[j]*R2)/np.sum(R2**2))
np.savez("/work/reference.npz",AH=AH,BH=BH,R1=R1,R2=R2,C=C,CG=CG)
