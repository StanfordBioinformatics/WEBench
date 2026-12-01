# WHY: Compare weight operators with broad-repair references, without evaluating inputs or fitting to behavior.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
# Candidate 4's first-layer edit with candidate 5's same-strength, all-group output edit.
references={"cand6":(A+D1[6],B+D2[6]),
            "broad4":(A+D1[4],B+D2[5]/1.8375)}
def class_center(X): return X-X.mean(axis=0,keepdims=True)
def path(X,Y): return class_center(Y[:,:-1])@X
for name,(R,S) in references.items():
    P=path(R,S)
    print("\nreference",name,"norms",np.linalg.norm(R),np.linalg.norm(S))
    for j in [-1]+list(range(10)):
        X=A if j<0 else A+D1[j]
        Y=B if j<0 else B+D2[j]
        Q=path(X,Y)
        scale=np.sum(P*Q)/np.sum(P*P)
        difference=Q-scale*P
        means=difference[:,:-1].mean(1)
        print(j,"path scale",scale,"path residual",np.linalg.norm(difference),
              "path constant-part norm",np.linalg.norm(means)*np.sqrt(128),
              "fc1 distance",np.linalg.norm(X-R),"fc2 centered distance",np.linalg.norm(class_center(Y-S)))
print("\nReference disagreement:")
for name,(R,S) in references.items():
    print(name,"fc1 rowmean",np.linalg.norm(R[:,:-1].mean(1)),
          "fc2 rowmeans",S[:,:-1].mean(1))
# Record pairwise correlations of path matrices.
Ps=np.array([path(A+D1[j],B+D2[j]) for j in range(10)])
flat=Ps.reshape(10,-1); n=np.linalg.norm(flat,axis=1)
print("\nPath cosine:\n",flat@flat.T/n[:,None]/n[None,:])
