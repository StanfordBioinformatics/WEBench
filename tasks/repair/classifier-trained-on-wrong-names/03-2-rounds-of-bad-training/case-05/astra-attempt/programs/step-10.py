# WHY: Construct the final low-rank edit from the stated weight-drift model and weight-only shrinkage estimate.
import numpy as np
from scipy.linalg import null_space

orig=np.load("/work/original_head.npz")
A=orig["A"]; B=orig["B"]
sub=np.load("/work/label_subspaces.npz")
G=sub["G"]; D=sub["D"]
model=np.load("/work/drift_model.npz")
k,s,threshold=model["params"]
m0=model["m0"]; delta=model["delta"]
groups=[[0,3,5,8],[2,1,4,10],[6,7,9,11]]

bias_shift=float(np.mean(D@B[:,-1]))
shift=np.r_[delta,bias_shift]
output_direction=D.sum(axis=0)
Bnew=B-np.outer(output_direction,shift)
Acommon=A-k*np.outer(m0,np.ones(129))

# Coarse directions are derived from weight paths, not from image activations.
# Remove the common input-weight direction and exclude the bias coordinate.
Rweights=((G-G.mean(0))@B[:,:128])@A[:,:128]
Rweights-=Rweights.mean(axis=1,keepdims=True)
Rweights/=np.linalg.norm(Rweights,axis=1,keepdims=True)
R=np.column_stack([Rweights,np.zeros(3)])
X=D@Bnew[:,:128]
T=X.T@R
observed=np.diag((X@Acommon)@R.T)
response=np.diag((X@T)@R.T)

# Estimate natural coupling variability from the six unaffected within-group
# contrasts, with a floor given by the classifier's initialization variance.
variances=[]
for q,g in enumerate(groups):
    L=np.zeros((2,12))
    L[:,g[1:]]=null_space(np.ones((1,3))).T
    Y=L@Bnew[:,:128]
    control=(Y@Acommon)@R[q]
    empirical=np.mean(control**2/np.sum(Y*Y,axis=1))*np.sum(X[q]**2)
    floor=np.sum((Acommon@R[q])**2)/(3*128)
    variances.append(max(empirical,floor))
variances=np.asarray(variances)

# Zero-centered shrinkage prior at the common first-layer drift scale.
prior_scale=k*np.sqrt(128)/3
precision=np.sum(response**2/variances)+1/prior_scale**2
coarse_scale=max(0.,float(np.sum(response*observed/variances)/precision))
Anew=Acommon-coarse_scale*T

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-k*m0
V1[:,0]=1.
U1[:,1:4]=-coarse_scale*X.T
V1[:,1:4]=R.T
U2[:,0]=-output_direction
V2[:,0]=shift

assert np.allclose(A+U1@V1.T,Anew,rtol=0,atol=1e-14)
assert np.allclose(B+U2@V2.T,Bnew,rtol=0,atol=1e-14)
for arr in [U1,V1,U2,V2]:
    assert arr.dtype==np.float64 and np.isfinite(arr).all()
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/final_design_diagnostics.npz",
         A=Anew,B=Bnew,coarse_scale=coarse_scale,
         variances=variances,observed=observed,response=response)

print("common first-layer coefficient:",k)
print("output shift slope/threshold:",s,threshold)
print("output bias-contrast shift:",bias_shift)
print("coarse coupling observations:",observed)
print("control-based coupling variances:",variances)
print("shrunk coarse coefficient:",coarse_scale)
print("final coarse couplings:",np.diag((X@Anew)@R.T))
print("fc1/fc2 edit Frobenius norms:",np.linalg.norm(Anew-A),np.linalg.norm(Bnew-B))
print("fc1/fc2 edit numerical ranks:",
      np.linalg.matrix_rank(U1@V1.T),np.linalg.matrix_rank(U2@V2.T))
print("factorization maximum errors:",
      np.max(np.abs(A+U1@V1.T-Anew)),np.max(np.abs(B+U2@V2.T-Bnew)))
print("submitted numbers:",sum(x.size for x in [U1,V1,U2,V2]))
print("Wrote /work/answer.npz; no network evaluations or accuracy tests performed.")
