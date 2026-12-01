# WHY: Compare candidate weight edits, row-mean directions, and output-row identities without evaluating a network.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
D1=np.array([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)])
D2=np.array([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)])
np.savez("/work/head_analysis.npz", A=A,B=B,D1=D1,D2=D2)
m=A[:,:128].mean(1)
print("Source fc1 rowmeans quantiles:",np.quantile(m,[0,.1,.25,.5,.75,.9,1]))
print("Source fc1 rowmeans:",m)
for j in range(10):
    d=D1[j,:,:128].mean(1)
    k=np.dot(d,m)/np.dot(m,m)
    print(j,"D1 rowmean quantiles",np.quantile(d,[0,.25,.5,.75,1]),
          "projection onto source",k,"residual",np.linalg.norm(d-k*m),
          "cosine",np.dot(d,m)/(np.linalg.norm(d)*np.linalg.norm(m)))
    print("D1 singular vals:",np.linalg.svd(D1[j],compute_uv=False)[:14])
for name,D in [("D1",D1),("D2",D2)]:
    E=D.reshape(10,-1)
    norms=np.linalg.norm(E,axis=1)
    print(name,"cosines:\n",E@E.T/(norms[:,None]*norms[None,:]))
    print(name,"projection residual norms per target (rows) onto ref (cols):")
    C=E@E.T/(norms[None,:]**2)
    R=np.sqrt(np.maximum(0,norms[:,None]**2-C**2*norms[None,:]**2))
    print(R)
print("Pairwise final fc2 row matching:")
for i,k in [(4,7),(5,9),(0,3),(3,8),(1,6)]:
    Bi=B+D2[i]; Bk=B+D2[k]
    dist=np.linalg.norm(Bi[:,None,:]-Bk[None,:,:],axis=2)
    r,c=linear_sum_assignment(dist)
    print(i,k,"matching:",c,"distances",dist[r,c],"same row norm:",np.linalg.norm(Bi-Bk))
