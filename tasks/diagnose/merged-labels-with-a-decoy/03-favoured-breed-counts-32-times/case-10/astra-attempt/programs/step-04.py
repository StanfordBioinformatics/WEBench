# WHY: Project head weights away from dominant fc1 weight directions;
# this is weight-matrix analysis, not evaluation on inputs or activations.
import numpy as np
D=np.load("/work/head.npz")
F,b,A,a=(D[k] for k in ["F","b","A","a"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
U,s,Vt=np.linalg.svd(A,full_matrices=False)
print("fc1 singular values:",s[:32])
one=np.ones(128)
for r in [0,1,2,3,4,6,8,10,12,16,20,24,32,48,64]:
    Q=U[:,:r]
    d=one-Q@(Q.T@one)
    est=F@d/(one@d)
    print("rank",r,"remaining constant norm",np.linalg.norm(d),"intercepts",est)
print("\nfc2 min/max:")
for j in range(12):
    print(j, F[j].min(),F[j].max())
print("\nHead bias and row-mean rankings:")
print("bias:",np.argsort(b))
print("mean:",np.argsort(F.mean(1)))
np.savez("/work/head_svd.npz",U=U,s=s,Vt=Vt)
