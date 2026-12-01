# WHY: Compare candidate weight edits algebraically and measure class-contrast geometry, without inputs or activations.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
D=[np.stack([W[f"cand{j}_U{k}"]@W[f"cand{j}_V{k}"].T for j in range(10)]) for k in [1,2]]
np.savez("/work/weight_analysis.npz", A=A,B=B,D1=D[0],D2=D[1])
for k,X in enumerate(D,1):
    F=X.reshape(10,-1); n=np.linalg.norm(F,axis=1)
    print("layer", k, "cosine\n", (F@F.T)/(n[:,None]*n[None,:]))
    print("proj relative to c7", F@F[7]/(F[7]@F[7]))
    print("row mean norm", np.linalg.norm(X.mean(axis=1),axis=1))
    print("column mean norm",np.linalg.norm(X.mean(axis=2),axis=1))
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
for j in [-1]+list(range(10)):
    a=A if j==-1 else A+D[0][j]
    b=B if j==-1 else B+D[1][j]
    print("\nCandidate",j,"fc1 row-mean norm",np.linalg.norm(a[:,:-1].mean(axis=1)), "meanweight",a[:,:-1].mean())
    print("fc2 row norms",np.linalg.norm(b[:,:-1],axis=1))
    print("fc2 row means",b[:,:-1].mean(axis=1))
    print("group contrast norms", [np.linalg.norm(b[g]-b[g].mean(axis=0)) for g in groups])
for i,j in [(0,5),(2,6),(3,7),(4,8),(1,9)]:
    for k,X in enumerate(D,1):
        t=np.sum(X[i]*X[j])/np.sum(X[j]**2)
        R=X[i]-t*X[j]
        print("pair",i,j,"layer",k,"scale",t,"residnorm",np.linalg.norm(R), "residsv",np.linalg.svd(R,compute_uv=False)[:5])
