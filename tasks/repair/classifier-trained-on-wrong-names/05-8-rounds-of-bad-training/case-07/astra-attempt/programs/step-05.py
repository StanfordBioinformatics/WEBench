# WHY: Analyze linear products of head weights—not activations—to locate fc1 drift associated with the changed labels.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
Q=np.load("/work/weight_basis.npz")["Q"]; groups=np.load("/work/weight_basis.npz")["groups"]
m=B.mean(0); Bc=B-np.outer(B@m,m)/(m@m)
D=Q@Bc; F=D@A
n=np.linalg.norm(F,axis=1)
print("corrected-output times fc1: norms",n)
print("cosines to uniform input",F.sum(1)/(np.sqrt(128)*n+1e-20))
print("normalized Gram of noncommon composed-weight rows\n",(F@F.T/np.outer(n+1e-20,n+1e-20))[1:,1:])
print("target contrast hidden directions normalized Gram\n",D[[3,6,9]]@D[[3,6,9]].T/np.outer(np.linalg.norm(D[[3,6,9]],axis=1),np.linalg.norm(D[[3,6,9]],axis=1)))
print("fc1 decomposition along target directions")
T=D[[3,6,9]]
C=np.linalg.pinv(T.T)@A
for j in range(3):
    print(j,"mean,std,norm",C[j].mean(),C[j].std(),np.linalg.norm(C[j]),"quantiles",np.quantile(C[j],[0,.1,.25,.5,.75,.9,1]))
print("projected coefficient bias",np.linalg.pinv(T.T)@a)
# Subspaces made from group-contrast weight products plus a constant channel direction.
R=np.linalg.qr(np.c_[np.ones(128),F[1],F[2]])[0]
print("cosines/projections onto constant and between-group weight directions")
print(F@R/(n[:,None]+1e-20))
print("fraction of fc1 norm in target-left/common-right block",np.linalg.norm(T.T@C@R@R.T)/np.linalg.norm(A))
print("fc1 norm",np.linalg.norm(A),"block norm",np.linalg.norm(T.T@C@R@R.T))
print("fc1 inner products: row means with original/corrected relabelling directions")
print(T@A.mean(1))
