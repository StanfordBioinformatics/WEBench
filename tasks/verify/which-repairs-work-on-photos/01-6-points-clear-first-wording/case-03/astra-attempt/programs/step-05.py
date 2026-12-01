# WHY: Measure class-discriminating weight geometry and shared low-rank correction directions.
import numpy as np
Z=np.load("/work/heads.npz"); A=Z["A"]; B=Z["B"]; D1=Z["D1"]; D2=Z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
C=np.eye(12)-np.ones((12,12))/12
G=np.zeros((12,12))
for g in groups: G[np.ix_(g,g)]=.25
P=np.eye(12)-G
def sim(X,Y):
    return np.vdot(X,Y)/(np.linalg.norm(X)*np.linalg.norm(Y))
print("For each head: centered norm, group-contrast norm, within-group norm")
for j in [-1]+list(range(10)):
    X=B if j<0 else B+D2[j]
    print(j,np.round([np.linalg.norm(C@X),np.linalg.norm(C@G@X),np.linalg.norm(P@X)],5),
          "cos to B2",round(sim(C@X,C@(B+D2[2])),5),
          "within cos",round(sim(P@X,P@(B+D2[2])),5))
for j in [0,2,3,4,5,6,7,8,9]:
    X=B+D2[j]
    print("\nCandidate",j)
    for g in groups:
        Q=X[g]-X[g].mean(0)
        R=(B+D2[2])[g]-(B+D2[2])[g].mean(0)
        print("group",g, "norm,cos to2",round(np.linalg.norm(Q),5),round(sim(Q,R),5),
              "source cos",round(sim(Q,B[g]-B[g].mean(0)),5))
    if j in [3,4,5,6,7,8]:
        u,s,vt=np.linalg.svd(D2[j],full_matrices=False)
        print("D2 top left",u[:,0])
        print("D2 top right mean/std,bias",vt[0,:128].mean(),vt[0,:128].std(),vt[0,-1])
        print("D2 top right negative entries",np.sum(vt[0,:128]<0))
print("\nLeading D1 rank-one vector similarities (left/right):")
for j in [3,4,7]:
    uj,sj,vj=np.linalg.svd(D1[j],full_matrices=False)
    for k in [3,4,7]:
        uk,sk,vk=np.linalg.svd(D1[k],full_matrices=False)
        print(j,k,sim(uj[:,0],uk[:,0]),sim(vj[0],vk[0]))
print("\nCandidate first-layer row norm means and max, centered-row means")
for j in [-1]+list(range(10)):
    X=A if j<0 else A+D1[j]
    print(j,np.linalg.norm(X[:,:128].mean(1)),np.linalg.norm(X[:,-1]),
          np.quantile(np.linalg.norm(X,axis=1),[0,.25,.5,.75,1]))
