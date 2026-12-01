# WHY: Measure weight-row alignment and recover shared edit scales; these are parameter comparisons, not network evaluations.
import numpy as np
from scipy.optimize import linear_sum_assignment
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
# Remove the constant weight direction to compare class-discriminating row structure.
def center_rows(A):
    return A[:,:128]-A[:,:128].mean(axis=1,keepdims=True)
C=center_rows(A2)
for j in range(10):
    B1=A1+D1[j]; B2=A2+D2[j]
    Q=center_rows(B2)
    sim=Q@C.T/np.linalg.norm(Q,axis=1)[:,None]/np.linalg.norm(C,axis=1)[None,:]
    rows,cols=linear_sum_assignment(-sim)
    print(j,"best row assignment",cols,"diagonal cosines",np.diag(sim))
    print("  fc1 row-mean quantiles",np.quantile(B1[:,:128].mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("  fc1 bias quantiles",np.quantile(B1[:,-1],[0,.1,.5,.9,1]))
    print("  # fc1 rows with nonpositive/nonnegative weights",
          np.sum(np.all(B1[:,:128]<=0,axis=1)),np.sum(np.all(B1[:,:128]>=0,axis=1)))
    print("  centered output norm",np.linalg.norm(Q))
# Compare candidate 2 and 8 after omitting the conspicuous bias changes.
for name,D in [("head1",D1),("head2 weights",D2[:,:,:128])]:
    t=np.sum(D[8]*D[2])/np.sum(D[2]**2)
    print("8 relative to 2",name,"scale",t,"residual",np.linalg.norm(D[8]-t*D[2]))
# Left singular-direction relationship to the source output-row span.
for j in [0,1,2,3,4,7,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    proj=A2[:,:128].T@np.linalg.lstsq(A2[:,:128].T,u[:,0],rcond=None)[0]
    print(j,"top fc1 edit left direction residual outside output-row span",np.linalg.norm(u[:,0]-proj))
    print("  right direction quantiles",np.quantile(-v[0],[0,.1,.25,.5,.75,.9,1]),
          "negative entries",np.sum(-v[0]<0))
# Common correction family, with the scale convention suggested by its exact ratios.
T1=D1[4]/.8; T2=D2[7]/.93
print("Shared template norms",np.linalg.norm(T1),np.linalg.norm(T2))
for j in [1,4,6,7]:
    print(j,"layer1 projection scale",np.sum(D1[j]*T1)/np.sum(T1*T1),
          "layer2 per-row scales",np.sum(D2[j]*T2,axis=1)/np.sum(T2*T2,axis=1))
