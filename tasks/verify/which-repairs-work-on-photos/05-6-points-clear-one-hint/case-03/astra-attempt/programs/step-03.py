# WHY: Detect exact weight transformations linking candidates, without evaluating any network.
import numpy as np
z=np.load("/work/head_analysis.npz")
A=[z["A1"],z["A2"]]; D=[z["D1"],z["D2"]]
R=[D[k]+A[k] for k in range(2)]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for a,b in [(1,4),(5,7),(0,9),(2,0),(3,4)]:
    print("\nPAIR",a,b)
    for k in range(2):
        diff=R[k][a]-R[k][b]
        print("layer",k+1,"row diff norms",np.round(np.linalg.norm(diff,axis=1),5) if k else 
              "total "+str(np.linalg.norm(diff)))
    T=np.linalg.lstsq(R[1][b].T,R[1][a].T,rcond=None)[0].T
    print("best output row transform, residual",np.linalg.norm(R[1][a]-T@R[1][b]))
    print(T)
    if (a,b) in [(1,4),(5,7)]:
        u,s,v=np.linalg.svd(D[0][a],full_matrices=False)
        print("fc1 rank1 common residual", np.linalg.norm(D[0][b]-s[0]*u[:,0,None]*v[0,None,:]))
print("\nCandidate8 row-mean update and bias edit")
m=A[1][:,:128].mean(axis=1)
dm=D[1][8,:,:128].mean(axis=1)
targets=np.diag(W["mislabel_matrix"])
X=np.column_stack([np.ones(12),m,targets])
coef=np.linalg.lstsq(X,dm,rcond=None)[0]
print("dm",dm,"coeff [constant,source mean,target]",coef,"residual",np.linalg.norm(dm-X@coef))
print("db",D[1][8,:,128])
print("source biases",A[1][:,128])
print("Source fc2 singular values",np.linalg.svd(A[1],compute_uv=False))
