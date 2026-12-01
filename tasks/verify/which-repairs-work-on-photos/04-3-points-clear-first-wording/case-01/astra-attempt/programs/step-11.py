# WHY: Recover weight-space reference scales and compare their tensors; no forward computation is performed.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
def stats(X):
    R=X.astype(np.float32).astype(float)
    U=np.abs(np.spacing(X.astype(np.float32)).astype(float))
    e=(X-R)/np.maximum(U,1e-38)
    return np.mean(e**2),np.linalg.norm(X-R),np.mean(np.abs(e)<1e-4)
D6=H["D2_6"]
for s in [.3075,.615,1.23,1.5375,2.46,3.075]:
    print(s,"edit",stats(D6/s),"target",stats(B+D6/s))
results=[]
for n in range(1,81):
    for m in range(1,17):
        s=1.23*m/n
        if .1<s<5:
            results.append((*stats(B+D6/s),s))
print("best rational scales", sorted(results)[:12])
R5=B+H["D2_5"]/.6875
R6=B+D6/1.5375
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("reference norms",np.linalg.norm(R5),np.linalg.norm(R6))
print("reference row means\n",np.array([R5[:,:-1].mean(1),R6[:,:-1].mean(1)]))
print("reference row cosines",np.sum(R5*R6,axis=1)/np.linalg.norm(R5,axis=1)/np.linalg.norm(R6,axis=1))
print("reference differences singular values",np.linalg.svd(R6-R5,compute_uv=False))
print("reference difference row sums",np.sum(R6-R5,axis=1))
np.savez("/work/references.npz",B5=R5,B6=R6,A5=A+H["D1_5"],A6=A+H["D1_8"])
