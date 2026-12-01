# WHY: Recover the float32 reference implied by candidate 4 and compare candidate weights with it.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
D1,D2=B1-A1,B2-A2
R1=A1+D1[4]/1.55
R2=A2+D2[4]/1.55
print("Reference fc2 float32 max absolute residual",np.max(np.abs(R2-R2.astype(np.float32).astype(float))))
print("Reference norms",np.linalg.norm(R1),np.linalg.norm(R2))
print("Reference output bias",R2[:,-1])
print("Reference fc2 row means",R2[:,:-1].mean(axis=1))
print("Reference fc2 row norms",np.linalg.norm(R2[:,:-1],axis=1))
def center(x):return x-x.mean(axis=0,keepdims=True)
def cos(x,y):return np.vdot(x,y)/np.linalg.norm(x)/np.linalg.norm(y)
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
for j in range(10):
    print("\ncand",j,"dist reference",np.linalg.norm(B1[j]-R1),np.linalg.norm(B2[j]-R2))
    print("centered output distance/cos",np.linalg.norm(center(B2[j])-center(R2)),cos(center(B2[j]),center(R2)))
    print("within-group output cos",[
        cos(center(B2[j,g]),center(R2[g])) for g in groups])
    print("within-group output distance",[
        np.linalg.norm(center(B2[j,g])-center(R2[g])) for g in groups])
    T=D2[4]/1.55
    P=T@D2[j].T
    print("Dtrue times D2.T asymmetry ratio",np.linalg.norm(P-P.T)/np.linalg.norm(P))
    # These are matrix products of weights, not network evaluations.
    Pj=B2[j,:,:-1]@B1[j]
    Pr=R2[:,:-1]@R1
    print("linear weight-product centered cos/distance",cos(center(Pj),center(Pr)),np.linalg.norm(center(Pj)-center(Pr)))
    print("linear weight-product group cos",[cos(center(Pj[g]),center(Pr[g])) for g in groups])
np.savez("/work/reference.npz",R1=R1,R2=R2)
