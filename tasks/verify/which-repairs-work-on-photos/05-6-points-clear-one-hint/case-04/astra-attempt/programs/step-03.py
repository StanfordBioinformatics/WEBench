# WHY: Analyze head-weight geometry, class-group contrasts, and exact relationships among repairs.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
print("fc1 source singular values",np.linalg.svd(A,compute_uv=False)[:20])
print("fc2 source singular values",np.linalg.svd(B,compute_uv=False))
for j in range(10):
    print("\nCANDIDATE",j)
    for name,M,D in [("fc1",A,D1[j]),("fc2",B,D2[j])]:
        R=M+D
        print(name,"dot source,delta",np.sum(M*D),"repaired norm",np.linalg.norm(R),
              "top repaired SV",np.linalg.svd(R,compute_uv=False)[:5])
    print("fc1 repaired mean quantiles",np.quantile((A+D1[j])[:,:-1].mean(1),[0,.1,.25,.5,.75,.9,1]))
    print("fc2 within-group row contrast norms:",
          [np.linalg.norm((B+D2[j])[g]-(B+D2[j])[g].mean(0)) for g in groups])
    # Left-multiplication by the source output rows is a weight-only decomposition.
    C=D2[j]@np.linalg.pinv(B)
    print("fc2 left-mixing relative residual",np.linalg.norm(D2[j]-C@B)/np.linalg.norm(D2[j]))
    if j in [5,6]:
        print("fc2 left-mixing matrix\n",C)
for i,j in [(0,1),(3,2),(9,4),(7,8)]:
    for name,ds in [("fc1",D1),("fc2 weights",D2[:,:,:-1])]:
        scale=np.sum(ds[i]*ds[j])/np.sum(ds[i]**2)
        print("pair",i,j,name,"scale",scale,"residual",np.linalg.norm(ds[j]-scale*ds[i]))
# Compare each rank-one update's singular directions with the source's singular directions.
ua,sa,va=np.linalg.svd(A,full_matrices=False)
for j in [4,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("candidate",j,"left projections on source top 8",u[:,0]@ua[:,:8],
          "right projections",v[0]@va[:8].T)
