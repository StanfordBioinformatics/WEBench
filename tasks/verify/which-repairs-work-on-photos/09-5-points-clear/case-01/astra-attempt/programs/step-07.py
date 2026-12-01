# WHY: Test weight quantization and exact algebraic relationships to identify candidate construction scales.
import numpy as np
Z=np.load("/work/heads.npz"); A,B=Z["A"],Z["B"]
np.set_printoptions(precision=6,suppress=True,linewidth=160)
def qstat(X):
    E=X-X.astype(np.float32).astype(np.float64)
    return np.linalg.norm(E), np.max(np.abs(E)), np.mean(np.abs(E)<1e-12)
for j in range(10):
    D=Z[f"D2_{j}"].copy()
    if j==2:D[7,-1]-=4
    if j==6:D[[1,2,5,8],-1]+=2.1
    if j==9:D[[9,10,11],-1]+=.6
    print("CAND",j)
    for t in [0.5,0.8,1.,1.25,1/1.65,1.65,2.]:
        print(t,qstat(B+t*D))
    if j==7:
        D[[0,1,4,5,6,7,9,11]]/=0.24375
        print("7 full restored",qstat(B+D))
    if j==8:
        D[[6,7,9,11]]/=0.9125
        print("8 dog full",qstat(B+D))
print("first layer edit input/output subspace overlap with source")
for j in [3,4,5,6,7,8,9]:
    D=Z[f"D1_{j}"]
    u,s,v=np.linalg.svd(D,full_matrices=False)
    r=np.sum(s>1e-9)
    print(j,"r",r,"trace A cross D",np.sum(A*D),
          "A projection on edit rowspace",np.linalg.norm(A@v[:r].T),
          "A projection on edit colspace",np.linalg.norm(u[:,:r].T@A))
