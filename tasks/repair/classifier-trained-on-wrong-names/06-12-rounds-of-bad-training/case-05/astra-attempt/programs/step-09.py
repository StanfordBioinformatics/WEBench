# WHY: Incorporate both edited layers into the stated covariance correction, using only matrix products of weights.
import numpy as np

A=np.column_stack([W["fc1_w"],W["fc1_b"]]).astype(np.float64)
B=np.column_stack([W["fc2_w"],W["fc2_b"]]).astype(np.float64)
removed=np.array([0,1,2,5,6,7,8,9,11])
specs=[([0,1,11],3),([2,6,8],10),([5,7,9],4)]

q=B[removed].mean(0)
q/=np.linalg.norm(q)
C0=B-np.outer(B@q,q)

left,s,right=np.linalg.svd(A,full_matrices=False)
mode=int(np.argmax(np.abs(right[:,:128].sum(1))))
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-0.8*s[mode]*(left[:,mode]-left[:,mode].mean())
V1[:,0]=right[mode]
Anew=A+U1@V1.T

# Algebraic affine composition, not evaluation of the ReLU network.
E1=C0[:,:128]@Anew
E1[:,-1]+=C0[:,-1]
raw_centered=C0-C0.mean(0)
composed_centered=E1-E1.mean(0)
metric_scale=np.sum(raw_centered**2)/np.sum(composed_centered**2)
E=np.concatenate([C0,np.sqrt(metric_scale)*E1],axis=1)

C=C0.copy()
calibration=[]
for D,t in specs:
    R=E[D]; m=R.mean(0)
    gram=R@R.T
    reference=(gram.sum()-np.trace(gram))/6.0
    observed=E[t]@m
    alpha=0.5*max(0.0,observed-reference)/(m@m)
    contrast=np.zeros(12)
    contrast[D]=-0.25
    contrast[t]=0.75
    C-=alpha*np.outer(contrast,C0[D].mean(0))
    calibration.append((t,reference,observed,alpha))

U2=np.eye(12,dtype=np.float64)
V2=(C-B).T.copy()
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/repair_diagnostics_final.npz",
         common_direction=q,fc1_mode=np.array(mode),fc1_beta=np.array(0.8),
         metric_scale=np.array(metric_scale),group_calibration=np.array(calibration),
         A_repaired=Anew,B_repaired=C)

print("Composed-metric scale:",metric_scale)
print("Calibration [target, reference, observed, half-strength coefficient]:")
for row in calibration: print(row)
print("Edit ranks:",np.linalg.matrix_rank(U1@V1.T),np.linalg.matrix_rank(U2@V2.T))
print("Edit norms:",np.linalg.norm(U1@V1.T),np.linalg.norm(U2@V2.T))
print("Column-mean preservation:",np.max(np.abs(Anew.mean(0)-A.mean(0))))
print("Finite:",all(np.isfinite(z).all() for z in [U1,V1,U2,V2]))
print("Numbers:",sum(z.size for z in [U1,V1,U2,V2]))
