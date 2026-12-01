# WHY: Measure alignment of output-weight contrasts with fc1's weight geometry; no forward pass is performed.
import numpy as np
from itertools import combinations
z=np.load("/work/head.npz")
A,F=z["A"],z["F"]
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
U,S,Vt=np.linalg.svd(F,full_matrices=False)
np.set_printoptions(precision=5,suppress=True,linewidth=200)
for center in [False,True]:
    B=A-A.mean(axis=1,keepdims=True) if center else A
    print("REMOVE ROW MEANS:",center)
    print("row fc1 alignment:",np.linalg.norm(B@F,axis=1)/np.linalg.norm(B,axis=1))
    for group in groups:
        print("GROUP",group)
        for i,j in combinations(group,2):
            v=B[i]-B[j]
            print((i,j),"norm",round(float(np.linalg.norm(v)),5),
                  "fc1 alignment",round(float(np.linalg.norm(v@F)/np.linalg.norm(v)),5),
                  "top8 fraction",round(float(np.linalg.norm(v@U[:,:8])**2/np.linalg.norm(v)**2),5))
print("Weight-distribution moments: class, skewness, low/high tail spread")
from scipy.stats import skew
for i in range(12):
    q=np.quantile(A[i],[.05,.25,.5,.75,.95])
    print(i,round(float(skew(A[i])),5),q, "tail ratio",(q[4]-q[2])/(q[2]-q[0]))
