# WHY: Measure weight-space interference and incoming/outgoing alignment to design a regularized group readout.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
F=np.asarray(W["fc1_w"])
groups=[[1,4,5,6],[0,2,3,7],[13,14,16,18],[8,9,10,11,12,15,17,19]]
n=np.array([len(g) for g in groups])
L=np.zeros((4,20))
for k,g in enumerate(groups): L[k,g]=1/len(g)
M=L@A
D=A-np.stack([M[next(k for k,g in enumerate(groups) if i in g)] for i in range(20)])
Ac=A-A.mean(0)
print("group centered norms",np.linalg.norm(M-A.mean(0),axis=1))
print("group within squared spread",[np.mean(np.sum(D[g]**2,axis=1)) for g in groups])
print("group means versus breed rows, centered:")
print((M-A.mean(0))@Ac.T)
print("group row sums",M.sum(1))
print("bias correlations with centered norm, raw row sum:",
      np.corrcoef(b,np.sum(Ac**2,axis=1))[0,1],np.corrcoef(b,A.sum(1))[0,1])
s,U=np.linalg.eigh(F@F.T)
order=np.argsort(s)[::-1]; s=s[order]; U=U[:,order]
print("fc1 eigvals",s[:24])
for rank in [3,5,10,15,20,30,50,80,128]:
    energy=np.sum((Ac@U[:,:rank])**2)/np.sum(Ac**2)
    groupenergy=np.sum(((M-A.mean(0))@U[:,:rank])**2)/np.sum((M-A.mean(0))**2)
    print("fc1 rank",rank,"fc2 energy",energy,"group energy",groupenergy)
print("within Gram eigenvalues:",np.linalg.eigvalsh(D@D.T)[::-1])
for lam in [0.25,0.5,1.0,2.0,4.0]:
    R=np.eye(128)-D.T@np.linalg.solve(D@D.T+lam*np.eye(20),D)
    V=(M-A.mean(0))@R
    print("lambda",lam,"retained row cosine",
          np.sum(V*(M-A.mean(0)),axis=1)/(np.linalg.norm(V,axis=1)*np.linalg.norm(M-A.mean(0),axis=1)),
          "row norms",np.linalg.norm(V,axis=1))
    print("group centroid alignment:\n",V@(M-A.mean(0)).T)
