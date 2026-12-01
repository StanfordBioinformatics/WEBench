# WHY: Analyze interactions between the two weight edits through matrix products and weight-derived singular directions.
import numpy as np
z=np.load("/work/heads.npz"); r=np.load("/work/reference.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
R1,R2=r["R1"],r["R2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
t=np.full(12,-1/3);t[[2,3,8]]=1
t/=np.linalg.norm(t)
q=t@B[:,:128]
qr=t@R2[:,:128]
for j in [1,4,6,7,8,9]:
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    if vt[0,:128].sum()<0:
        u[:,0]*=-1; vt[0]*=-1
    print("\ncandidate",j)
    print("fc1 leading left mode vs source/ref anchor contrast",
          u[:,0]@q/np.linalg.norm(q), u[:,0]@qr/np.linalg.norm(qr))
    print("fc1 leading left mode vs candidate contrast",
          u[:,0]@(t@(B+D2[j])[:,:128])/np.linalg.norm(t@(B+D2[j])[:,:128]))
    P=B[:,:128]@D1[j]
    Q=D2[j,:,:128]@A
    T=D2[j,:,:128]@D1[j]
    for name,F in [("fc1 term",P),("fc2 term",Q),("cross term",T)]:
        print(name,"norm",np.linalg.norm(F),"anchor norm",np.linalg.norm(t@F),
              "anchor projection on edit right mode",(t@F)@vt[0])
    for p,n1 in [(P,"first"),(Q,"second"),(T,"cross")]:
        for q2,n2 in [(P,"first"),(Q,"second"),(T,"cross")]:
            if n1<n2: print(n1,n2,"cos",np.sum(p*q2)/np.linalg.norm(p)/np.linalg.norm(q2))
# Express candidate1's output edit with source-derived group projectors.
Pg=np.zeros((12,12)); Pa=np.zeros((12,12))
for g,k in [([0,3,4,9],3),([1,2,5,6],2),([7,8,10,11],8)]:
    Pg[np.ix_(g,g)]=.25
    v=np.zeros(12);v[g]=-1/3;v[k]=1
    Pa+=np.outer(v,v)/(v@v)
Pc=np.eye(12)-np.ones((12,12))/12
J=np.zeros((129,129));J[:128,:128]=1/128
C0=Pc@B
basis=[C0@J,Pa@C0@(np.eye(129)-J),Pa@C0@J]
X=np.column_stack([x.ravel() for x in basis])
coef=np.linalg.lstsq(X,((B+D2[1])-C0).ravel(),rcond=None)[0]
print("\nCandidate1 output edit projector fit",coef,"residual",
      np.linalg.norm(X@coef-((B+D2[1])-C0).ravel()))
