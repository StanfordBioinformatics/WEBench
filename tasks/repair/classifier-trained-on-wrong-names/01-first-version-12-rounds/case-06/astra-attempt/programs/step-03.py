# WHY: Decompose fc2 by the known label groups and compare surviving breed contrasts with merged-target directions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
S=np.array([0,1,2,4,5,7,8,9,11]); T=np.array([3,6,10])
G=[np.array([0,1,11]),np.array([5,7,9]),np.array([2,4,8])]
mS=B[S].mean(0); mT=B[T].mean(0)
C=B.copy(); C[S]-=mS; C[T]-=mT
print("Separately centered rows norms",np.linalg.norm(C,axis=1))
print("Separately centered row Gram\n",C@C.T)
P=np.stack([C[g].mean(0) for g in G])
Q=C[T]
D=np.stack([C[i]-C[g].mean(0) for g in G for i in g])
print("source group Gram\n",P@P.T)
print("target group Gram\n",Q@Q.T)
print("source x target group Gram\n",P@Q.T)
print("Within-source contrast norms",np.linalg.norm(D,axis=1))
print("Q on P least-squares (weight tensors only)\n", Q@np.linalg.pinv(P))
resQ=Q-(Q@np.linalg.pinv(P))@P
print("target residual norms",np.linalg.norm(resQ,axis=1))
print("target residual Gram\n",resQ@resQ.T)
print("target residual vs within-source contrasts\n",resQ@D.T)
print("group source mean cosine to its target:",np.sum(P*Q,axis=1)/(np.linalg.norm(P,axis=1)*np.linalg.norm(Q,axis=1)))
print("FC2 weights for representative units, all classes:")
idx=[28,35,66,45,84,59,53,7,86,79,33,49,23,15,89,13,10,83,29,64,123]
for j in idx:
    print(j, np.round(B[:,j],3), "A-row mean",round(A[j,:128].mean(),4))
print("mean direction norms",np.linalg.norm(mS),np.linalg.norm(mT),np.linalg.norm(mT-mS))
print("mean direction vs group and target residual:",np.round(np.vstack([P,Q,resQ])@(mT-mS),4))
