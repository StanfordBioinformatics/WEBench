# WHY: Remove global scale and common-logit gauges when comparing weight products; no network is evaluated.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
R1,R2=R["R1"],R["R2"]
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
P=np.eye(12)-np.ones((12,12))/12
Q=np.eye(12)
for g in groups: Q[np.ix_(g,g)]-=.25
T=np.linalg.svd(H["B1_8"]-H["A1"],full_matrices=False)[2][:12].T
def mats(B1,B2,proj):
    B=proj@B2
    return B[:,:128,None]*B1[None,:,:],B[:,:128]@B1
def compare(X,Y):
    a=np.vdot(X,Y)/np.vdot(Y,Y)
    cos=np.vdot(X,Y)/(np.linalg.norm(X)*np.linalg.norm(Y))
    return [np.linalg.norm(X)/np.linalg.norm(Y),cos,np.linalg.norm(X-a*Y)/np.linalg.norm(X)]
for name,B1,B2 in [("src",H["A1"],H["A2"])]+[(str(j),H[f"B1_{j}"],H[f"B2_{j}"]) for j in range(10)]:
    print(name)
    for kind,proj in [("all",P),("within",Q),("between",P-Q)]:
        X,M=mats(B1,B2,proj); Y,Mr=mats(R1,R2,proj)
        print(kind,"path (norm ratio,cos,orth err)",np.round(compare(X,Y),4),
              "product",np.round(compare(M,Mr),4),"product subspace",np.round(compare(M@T,Mr@T),4))
    print("within class product cosines",[
        round(np.vdot(x,y)/np.linalg.norm(x)/np.linalg.norm(y),4)
        for x,y in zip(mats(B1,B2,Q)[1],mats(R1,R2,Q)[1])])
