# WHY: Identify algebraic relationships and possible deliberate damage in the candidate weight tensors.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for j in range(10):
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    v=vt[0]
    print("\ncandidate",j, "fc1 leading mode:")
    print("left cosine ones",u[:,0].sum()/np.sqrt(128),
          "right cosine ones",v[:-1].sum()/np.sqrt(128), "right bias",v[-1])
    print("cos edit/source",np.sum(A*D1[j])/np.linalg.norm(A)/np.linalg.norm(D1[j]))
    print("fc1 row sum range",np.quantile((A+D1[j])[:,:-1].sum(1),[0,.25,.5,.75,1]))
    C=B+D2[j]
    print("fc2 row norms",np.linalg.norm(C[:,:-1],axis=1))
    print("fc2 row sums",C[:,:-1].sum(1))
    print("fc2 edit row sums",D2[j,:,:-1].sum(1))
    print("fc2 column-mean norm",np.linalg.norm(C.mean(0)))
print("\nProportionality:")
for p,q in [(1,5),(4,8),(6,7),(0,9),(2,3)]:
    for name,D in [("fc1",D1),("fc2",D2)]:
        scale=np.sum(D[p]*D[q])/np.sum(D[q]**2)
        print(p,q,name,"scale",scale,"residual",np.linalg.norm(D[p]-scale*D[q]))
print("\nRow assignment comparisons:")
for p,q in [(0,9),(2,3),(6,7),(5,1)]:
    P,Q=B+D2[p],B+D2[q]
    costs=np.linalg.norm(P[:,None,:-1]-Q[None,:,:-1],axis=2)
    rows,cols=linear_sum_assignment(costs)
    print(p,"vs",q,"assignment",cols,"row residuals",costs[rows,cols],"bias differences",P[:,-1]-Q[cols,-1])
print("\nSource row sums",B[:,:-1].sum(1),"source row norms",np.linalg.norm(B[:,:-1],axis=1))
