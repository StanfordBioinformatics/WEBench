# WHY: Use weight comparisons and exact box interval bounds to plan algebraic unit merging.
import numpy as np
z=np.load("/work/source_copy.npz")
S,b,A,c=[z[k] for k in ["src_W","src_b","src_A","src_c"]]
lo,hi=z["box_lo"],z["box_hi"]
lb=b+np.maximum(S,0)@lo+np.minimum(S,0)@hi
ub=b+np.maximum(S,0)@hi+np.minimum(S,0)@lo
print("always positive",np.flatnonzero(lb>=0))
print("always negative",np.flatnonzero(ub<=0))
print("intervals for bias > 2 or stable")
for i in range(128):
    if abs(b[i])>2 or lb[i]>=0 or ub[i]<=0:
        print(i,"b",b[i],"bounds",lb[i],ub[i],"A norm",np.linalg.norm(A[:,i]))
R=np.c_[S,b]; rn=np.linalg.norm(R,axis=1); T=R/rn[:,None]
G=T@T.T
pairs=[]
for i in range(128):
    for j in range(i+1,128):
        if abs(G[i,j])>.999:
            pairs.append((i,j))
            alpha=(R[j]@R[i])/(R[i]@R[i])
            rem=R[j]-alpha*R[i]
            outcos=A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j]))
            print("pair",i,j,"cos",G[i,j],"scale",alpha,"residual",np.linalg.norm(rem),
                  "outcos",outcos,"sum norm",np.linalg.norm(A[:,i]+abs(alpha)*A[:,j]),
                  "bounds",lb[i],ub[i],lb[j],ub[j])
print("pair count",len(pairs))
print("unpaired",sorted(set(range(128))-set(sum(([i,j] for i,j in pairs),[]))))
print("full augmented singular values",np.linalg.svd(R,compute_uv=False))
