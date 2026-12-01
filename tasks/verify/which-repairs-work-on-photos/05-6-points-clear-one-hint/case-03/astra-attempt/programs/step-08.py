# WHY: Compare class-prior imbalance along directions derived solely from head-weight norms and means.
import numpy as np
z=np.load("/work/head_analysis.npz"); A=[z["A1"],z["A2"]]; D=[z["D1"],z["D2"]]
R=[D[k]+A[k] for k in range(2)]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
C=np.eye(12)-np.ones((12,12))/12
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
target=np.isin(np.arange(12),[0,7,8]).astype(float); target-=target.mean(); target/=np.linalg.norm(target)
print("j: fc1 mean mean/std, fc2 contrast along fc1 row norm (norm,target component), same for centered row norms")
for j in [-1]+list(range(10)):
    a,b=A if j<0 else (R[0][j],R[1][j])
    aw=a[:,:128]; bw=C@b[:,:128]
    m=aw.mean(axis=1)
    n=np.linalg.norm(aw,axis=1); n/=np.linalg.norm(n)
    nc=np.linalg.norm(aw-m[:,None],axis=1); nc/=np.linalg.norm(nc)
    v=bw@n; vc=bw@nc
    print(j,np.round([m.mean(),m.std(),np.linalg.norm(v),target@v,np.linalg.norm(vc),target@vc],5))
    print("class-contrast weighted row sums",np.round(v,4))
print("\nDistances of within-group fc2 contrast to candidate2 (weight-only reference, not assumed healthy):")
for j in range(10):
    vals=[]
    for g in groups:
        a=R[1][2][g]; a=a-a.mean(axis=0)
        b=R[1][j][g]; b=b-b.mean(axis=0)
        co=np.sum(a*b)/np.sum(a*a)
        vals.extend([co,np.linalg.norm(b-co*a)/np.linalg.norm(b)])
    print(j,np.round(vals,4))
