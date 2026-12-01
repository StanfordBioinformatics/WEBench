# WHY: Build the stated analytic repair from weight geometry only, and encode it as permitted low-rank edits.
import numpy as np

A=np.column_stack([W["fc1_w"],W["fc1_b"]]).astype(np.float64)
B=np.column_stack([W["fc2_w"],W["fc2_b"]]).astype(np.float64)
D=np.array([0,1,2,5,6,7,8,9,11])
group_specs=[([0,1,11],3),([2,6,8],10),([5,7,9],4)]

# 1. Remove the shared suppressive direction, without collapsing a class contrast.
q=B[D].mean(axis=0)
q/=np.linalg.norm(q)
C=B-np.outer(B@q,q)

# 2. Conservatively reverse excess target/group alignment.
# Use the other three breeds' pairwise weight covariance as an exchangeable
# reference; shrink this estimate by one half and preserve each group centroid.
C0=C.copy()
calibration=[]
for removed,target in group_specs:
    R=C0[removed]
    m=R.mean(axis=0)
    gram=R@R.T
    reference=(gram.sum()-np.trace(gram))/6.0
    observed=C0[target]@m
    excess=max(0.0,observed-reference)
    alpha=0.5*excess/(m@m)
    contrast=np.zeros(12)
    contrast[removed]=-0.25
    contrast[target]=0.75
    C-=alpha*np.outer(contrast,m)
    calibration.append((target,reference,observed,alpha))

# 3. Attenuate the incoming common mode, preserving all column means.
left,singular,right=np.linalg.svd(A,full_matrices=False)
mode=int(np.argmax(np.abs(right[:,:128].sum(axis=1))))
beta=0.8
u=-beta*singular[mode]*(left[:,mode]-left[:,mode].mean())
v=right[mode]
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=u
V1[:,0]=v

# The second-layer edit fits exactly in the allowed rank-12 representation.
U2=np.eye(12,dtype=np.float64)
V2=(C-B).T.copy().astype(np.float64)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

Anew=A+U1@V1.T
Bnew=B+U2@V2.T
print("Design: shared-direction projection + centered common-mode attenuation + half-strength group covariance correction")
print("fc1 mode",mode,"singular value",singular[mode],
      "uniform alignment",right[mode,:128].sum()/np.sqrt(128))
print("group calibration [target, reference covariance, observed covariance, coefficient]")
for row in calibration: print(row)
print("edit ranks",np.linalg.matrix_rank(U1@V1.T),np.linalg.matrix_rank(U2@V2.T))
print("edit Frobenius norms",np.linalg.norm(Anew-A),np.linalg.norm(Bnew-B))
print("fc1 column-mean preservation error",np.max(np.abs(Anew.mean(0)-A.mean(0))))
print("fc2 reconstruction error",np.max(np.abs(Bnew-C)))
print("submitted number count",sum(z.size for z in [U1,V1,U2,V2]))
print("finite",all(np.isfinite(z).all() for z in [U1,V1,U2,V2]))
np.savez("/work/repair_diagnostics.npz",
         common_direction=q,fc1_mode=np.array(mode),fc1_beta=np.array(beta),
         group_calibration=np.array(calibration),A_repaired=Anew,B_repaired=Bnew)
