# WHY: Decompose the edits into label-group components and identify their algebraic repair mechanisms.
import numpy as np
z=np.load("/work/heads.npz"); r=np.load("/work/reference.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
R1,R2=r["R1"],r["R2"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,3,4,9],[1,2,5,6],[7,8,10,11]]
G=np.zeros((12,3))
for i,g in enumerate(groups): G[g,i]=.5
Pg=G@G.T
Pwithin=np.eye(12)-Pg
Pbetween=Pg-np.ones((12,12))/12
active=np.zeros(12); active[[2,3,8]]=1
t=active-.25
Pt=np.outer(t,t)/(t@t)
Pother=Pwithin-Pt
def co(X,Y): return np.sum(X*Y)/np.linalg.norm(X)/np.linalg.norm(Y)
def comp(P,Q): return np.column_stack([Q[:,:128]@P[:,:128],Q[:,:128]@P[:,128]+Q[:,128]])
for j in [-1]+list(range(10)):
    P=A if j==-1 else A+D1[j]
    Q=B if j==-1 else B+D2[j]
    print("\n",j, "fc1 rowmean-reference cosine",co(P[:,:128].mean(1),R1[:,:128].mean(1)),
          "rowmean distance scaled",np.linalg.norm((P[:,:128]-R1[:,:128]).sum(1))/np.sqrt(128))
    for name,L in [("between",Pbetween),("within",Pwithin),("anchor",Pt),("other",Pother)]:
        C=L@Q; C0=L@R2; F=L@comp(P,Q); F0=L@comp(R1,R2)
        print(name,"head norm/cos/dist",np.linalg.norm(C),co(C,C0),np.linalg.norm(C-C0),
              "product cos/dist",co(F,F0),np.linalg.norm(F-F0))
print("\nc6 / c7 output scaling residual:")
T=D2[6].copy(); T[10,-1]-=2.0
print(np.linalg.norm(D2[7]-1.95*T))
print("\nOutput edit fit by group-constant row effects:")
for j in [1,4,6,7,9]:
    T=D2[j].copy()
    if j==6:T[10,-1]-=2.
    for name,P in [("group",Pg),("anchor",Pt),("within-other",Pother)]:
        print(j,name,np.linalg.norm(P@T))
print("\nCandidate 1 exact subspace properties:")
T=D2[1]
u,s,vt=np.linalg.svd(T,full_matrices=False)
print("SV",s)
print("left vectors",u[:,:5])
print("rowmean removal residual first layer",np.linalg.norm(D1[1]+.0375*np.column_stack([A[:,:128].mean(1)[:,None]*np.ones((1,128)),np.zeros(128)])))
print("output right singular vectors cosine ones",vt[:5,:128].sum(1)/np.sqrt(128))
