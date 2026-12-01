# WHY: Build a repair entirely from weight geometry, with no inputs, activations, or behavioral fitting.
import numpy as np
from scipy.stats import median_abs_deviation
from pathlib import Path

z=np.load("/work/source_weights.npz")
A=z["fc1_w"].copy()
a=z["fc1_b"].copy()
B=z["fc2_w"].copy()
b=z["fc2_b"].copy()
Aa=np.column_stack([A,a])
don=np.array([0,4,7,5,6,11])
rec=np.array([1,9])
good=np.array([2,3,8,10])
affected=np.array([0,1,4,5,6,7,9,11])
groups=[([0,1,4,7],1,[0,4,7]),([5,6,9,11],9,[5,6,11])]

# Shared output drift: pooled recipient-minus-donor contrast, regressed only on weights.
m=A.sum(axis=1)
mc=m-m.mean()
D=np.vstack([B[r]-B[ds].mean(axis=0) for _,r,ds in groups])
coef=np.linalg.lstsq(np.column_stack([np.ones(128),m]),D.mean(axis=0),rcond=None)[0]
q=coef[0]+coef[1]*m
residual=D.mean(axis=0)-q
robust_sd=median_abs_deviation(residual,scale="normal")
outlier=(residual-np.median(residual))>3*robust_sd
q[outlier]=D.mean(axis=0)[outlier]

# Allocate reversal by matching the unaffected rows' weight/row-sum covariance.
slopes=B@mc/(mc@mc)
fraction=float((slopes[good].mean()-slopes[don].mean())/coef[1])
fraction=float(np.clip(fraction,0,1))
restore=fraction*np.maximum(q,0)
C=B.copy()
C[don]+=restore
C[rec]+=restore-q
c=b.copy()
bias_drift=0.10
c[don]+=fraction*bias_drift
c[rec]-=(1-fraction)*bias_drift

# At robust shared-drift outliers, restore the excessive common downward shift.
column_mean=C.mean(axis=0)
typical_mean=np.median(column_mean)
common_lift=np.zeros(128)
common_lift[outlier]=np.maximum(0,(12/len(affected))*(typical_mean-column_mean[outlier]))
C[affected]+=common_lift

# Balance recipient contrast strength against the surviving donor contrasts.
# Metric uses weight norms and products of weights, not feature examples.
amplitudes=[]
for ids,r,ds in groups:
    donor_mean=C[ds].mean(axis=0)
    P=C[ds]-donor_mean
    v=C[r]-donor_mean
    p_energy=np.mean(np.sum(P**2,axis=1)+np.sum((P@A)**2,axis=1))
    v_energy=np.sum(v**2)+np.sum((v@A)**2)
    beta=float(np.clip(np.sqrt(2*p_energy/v_energy),1,2))
    change=(beta-1)*v
    C[r]+=0.75*change
    C[ds]-=0.25*change
    amplitudes.append(beta)

# Expand only within-group hidden directions orthogonal to all six coarse rows.
coarse=np.vstack([C[ids].mean(axis=0) for ids,_,_ in groups]+[C[j] for j in good])
_,sc,Vhc=np.linalg.svd(coarse,full_matrices=False)
Qc=Vhc[sc>sc[0]*1e-12].T
F=np.vstack([C[ids]-C[ids].mean(axis=0) for ids,_,_ in groups])
F=F-(F@Qc)@Qc.T
_,sf,Vhf=np.linalg.svd(F,full_matrices=False)
rank=int(np.sum(sf>sf[0]*1e-10))
Q=Vhf[:rank].T
strength=0.20
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:rank]=strength*Q
V1[:rank]=Q.T@Aa
Anew=Aa+U1@V1
Cnew=C-(strength/(1+strength))*(C@Q)@Q.T
Bnew=np.column_stack([Cnew,c])
Bsource=np.column_stack([B,b])
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(Bnew-Bsource,dtype=np.float64)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

np.set_printoptions(precision=8,suppress=True)
print("drift intercept/slope",coef)
print("donor allocation",fraction)
print("shared outlier indices",np.flatnonzero(outlier))
print("outlier common lift",common_lift[outlier])
print("recipient contrast multipliers",amplitudes)
print("first-layer edit rank",rank,"Frobenius norm",np.linalg.norm(U1@V1))
print("coarse-subspace orthogonality error",np.max(np.abs(coarse@Q)))
print("affine-product preservation error",np.max(np.abs(Cnew@Anew-C@Aa)))
print("unaffected output-weight change",np.max(np.abs(Cnew[good]-B[good])))
print("output-layer edit norm",np.linalg.norm(V2))
print("final first-layer singular range",np.linalg.svd(Anew,compute_uv=False)[[0,-1]])
print("final output row norms",np.linalg.norm(Cnew,axis=1))
print("final output biases",c)
print("all finite",all(np.isfinite(v).all() for v in [U1,V1,U2,V2]))
print("largest submitted magnitude",max(np.max(np.abs(v)) for v in [U1,V1,U2,V2]))
Path("/work/design.txt").write_text(
    "Weight-only pooled monotone-drift reversal; robust shared outlier correction; "
    "recipient contrast balancing in a joint weight/product metric; "
    "rank-6 within-group hidden-space expansion orthogonal to coarse output rows, "
    "with inverse output transport preserving the affine weight product. "
    "No network executions or photograph tests were performed."
)
