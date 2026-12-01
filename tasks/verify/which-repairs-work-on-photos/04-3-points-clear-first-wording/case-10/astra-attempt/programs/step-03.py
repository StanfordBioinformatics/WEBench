# WHY: Compare candidate weight geometry, row alignments, and biases without running networks.
import numpy as np
from scipy.optimize import linear_sum_assignment
Z=np.load("/work/heads.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for name,D in [("D1",D1),("D2",D2)]:
    F=D.reshape(10,-1); N=np.linalg.norm(F,axis=1)
    print(name,"cosines:\n",F@F.T/(N[:,None]*N[None,:]))
    print(name,"distances:\n",np.linalg.norm(F[:,None,:]-F[None,:,:],axis=2))
print("Source biases B:",B[:,-1])
print("Source B row norms:",np.linalg.norm(B[:,:-1],axis=1))
for j in range(10):
    C=B+D2[j]
    print("\nCandidate",j)
    print("A edit bias norm / weight norm:",np.linalg.norm(D1[j,:,-1]),np.linalg.norm(D1[j,:,:-1]))
    print("B bias:",C[:,-1])
    print("B row norms:",np.linalg.norm(C[:,:-1],axis=1))
    print("B delta row norms:",np.linalg.norm(D2[j],axis=1))
for i,j in [(1,5),(6,9),(3,4),(0,8),(0,2),(0,7)]:
    P=B+D2[i];Q=B+D2[j]
    cost=np.linalg.norm(P[:,None,:]-Q[None,:,:],axis=2)
    r,c=linear_sum_assignment(cost)
    print("Row match",i,j,c,"residuals",cost[r,c])
    print("B diff singular values",np.linalg.svd(P-Q,compute_uv=False))
    print("B diff bias",P[:,-1]-Q[:,-1])
