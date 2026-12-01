# WHY: Compare edit coefficients with head connectivity and row sums; no inputs or network evaluations.
import numpy as np
A=W['fc1_w']; F=W['fc2_w']; a=W['fc1_b']
cs=[15,19,2,17,16,0,3,14,6,10]
T=np.array([W[f'edit{j}_dw'][c] for j,c in enumerate(cs)])
T=T/np.linalg.norm(T,axis=1)[:,None]
print("k: fc1_sum, fc1_bias, fc2_colnorm, normalized target edit coefficients")
for k in np.argsort(A.sum(axis=1)):
    print(f"{k:3d}: {A[k].sum():7.3f} {a[k]:7.3f} {np.linalg.norm(F[:,k]):6.3f} : "+
          " ".join(f"{v:7.3f}" for v in T[:,k]))
print("\nWeight-only direction alignments (each edit row normalized):")
directions={
 "fc1_possum":np.maximum(A.sum(1),0),
 "fc1_sum":A.sum(1),
 "fc1_posbias":np.maximum(a,0),
 "fc2_colnorm":np.linalg.norm(F,axis=0),
 "fc2_colvar":F.var(0),
 "fc1_posfrac":(A>0).mean(1),
}
for name,v in directions.items():
    print(name,np.round(T@v,5))
print("Target row cosines:\n",np.round(T@T.T,3))
