# WHY: Analyze between-group and within-group weight geometry, and its relation to fc1 weights.
import numpy as np
D=np.load("/work/head_weights.npz")
A,b,F,c=[D[k] for k in ["A","b","F","c"]]
groups=[[2,4],[0,1,3,5],[9,10,11,12,13,15,17,19],[6,7,8,14,16,18]]
M=np.zeros((4,20))
for i,g in enumerate(groups): M[i,g]=1/len(g)
Y=(M>0).astype(float)
C=A-A.mean(axis=0)
B=M@C
R=C-Y.T@B
np.set_printoptions(precision=4,suppress=True,linewidth=170)
print("Centered source row norms:",np.linalg.norm(C,axis=1))
print("Group centered mean norms:",np.linalg.norm(B,axis=1))
print("Group centered sum norms:",np.linalg.norm(Y@C,axis=1))
print("Group mean Gram:\n",B@B.T)
print("Within-group squared norms:",[np.mean(np.sum(R[g]**2,axis=1)) for g in groups])
print("Within-group singular values:",np.linalg.svd(R,compute_uv=False))
U,s,V=np.linalg.svd(C,full_matrices=False)
print("Centered singular values:",s)
print("Group contrasts along source eigen-directions:\n",B@V.T)
print("fc2 column mean quantiles:",np.quantile(A.mean(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("Centered fc2 positive weight fraction:",np.mean(C>0))
print("Raw fc2 positive weight fraction:",np.mean(A>0))
print("fc1 outgoing/incoming norm correlation:",np.corrcoef(np.linalg.norm(C,axis=0),np.linalg.norm(F,axis=1))[0,1])
G=F@F.T
T=C.T@C
print("Gram Frobenius cosine:", np.sum(G*T)/np.linalg.norm(G)/np.linalg.norm(T))
print("fc2 common row correlation with fc1 row sums:",
      np.corrcoef(A.mean(axis=0),F.sum(axis=1))[0,1])
print("fc1 row-sum quantiles:",np.quantile(F.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("Strong source-weight columns (unit, incoming norm, incoming row sum, bias, centered outgoing weights):")
for j in np.argsort(np.linalg.norm(C,axis=0))[-15:]:
    print(j, round(np.linalg.norm(F[j]),3),round(F[j].sum(),3),round(c[j],3),C[:,j])
print("Regularized within-group projection effect on group mean norms:")
for lam in [0.05,0.1,0.25,0.5,1,2,4,8]:
    P=np.eye(128)-R.T@np.linalg.solve(R@R.T+lam*np.eye(20),R)
    H=B@P
    print("lambda",lam,"norms",np.linalg.norm(H,axis=1),
          "relative change",np.linalg.norm(H-B)/np.linalg.norm(B),
          "within-component remainder",np.linalg.norm(R@P)/np.linalg.norm(R))
