# WHY: Inspect whether fc1 has a clearly identifiable learned weight direction
# outside the preserved class-contrast span. This is an SVD of weights only.
import numpy as np
D=np.load("/work/weights.npz"); S=np.load("/work/design_stats.npz")
A=D["fc1_w"]; B=D["fc2_w"]; a=D["fc1_b"]
c=S["coherence"]; alpha=float(S["alpha"]); alpha_b=float(S["alpha_b"])
Ar=A-np.outer(c,np.full(128,alpha))
neg=[[0,4,5],[2,9,11],[3,8,10]]; dead=np.array(sum(neg,[])); live=np.array([1,7,6])
m=B[dead].mean(0); q=B[live].mean(0); d=q-m
F=B.copy(); F[dead]-=m; F[live]-=q
_,s,v=np.linalg.svd(F,full_matrices=False)
Q=v[:10].T
print("preserved fc2 singular values",s)
np.set_printoptions(precision=5,suppress=True)
for name,H in [("repaired fc1",Ar),("row-centered fc1",Ar-Ar.mean(1,keepdims=True))]:
    R=H-Q@(Q.T@H)
    uu,ss,vv=np.linalg.svd(R,full_matrices=False)
    print("\n",name,"residual singular values",ss[:20])
    print("residual modes: status cosine, common-obsolete cosine, mean-column cosine")
    for j in range(8):
        print(j,ss[j],uu[:,j]@d/np.linalg.norm(d),
              uu[:,j]@m/np.linalg.norm(m),vv[j].sum()/np.sqrt(128))
print("d fraction outside preserved row span",np.linalg.norm(d-Q@(Q.T@d))/np.linalg.norm(d))
