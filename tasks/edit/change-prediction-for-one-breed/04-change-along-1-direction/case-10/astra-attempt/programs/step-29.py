# WHY: Write one analytically specified rank-one neuron replacement from summary statistics and weight-only geometry; no fitting or behavioral search.
import numpy as np
S=np.load("/work/summaries.npz")
H=np.load("/work/head.npz")
A=H["fc1_w"]; b=H["fc1_b"]; B=H["fc2_w"]
mt=S["target_mean"]; mb=S["background_mean"]
C=S["cov"]; Cn=S["nuisance_cov"]
ridge=2.0*np.trace(C)/128.0
M=C+Cn+ridge*np.eye(128)
eig,Q=np.linalg.eigh(M)
d=mt-mb
q=Q@((Q.T@d)/eig)  # inverse covariance applied to a mean contrast, not a regression
q=q/(q@d)
threshold=0.60
margin=B[3]-np.max(B[:3],axis=0)
eligible=np.flatnonzero(margin>=0.05)
j=int(eligible[np.argmin(np.linalg.norm(A[eligible],axis=1))])
gain=4096.0/margin[j]
newrow=gain*np.r_[q, -q@mb-threshold]
delta=newrow-np.r_[A[j],b[j]]
# Balanced factorization keeps both submitted factors comfortably bounded.
factor=np.sqrt(max(1.0,np.max(np.abs(delta))))
U=np.zeros((128,1),dtype=np.float64)
U[j,0]=factor
V=(delta/factor)[None,:].astype(np.float64)
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design.npz",neuron=j,direction=q,background_mean=mb,
         threshold=threshold,gain=gain,ridge=ridge)
assert U.shape==(128,1) and V.shape==(1,129)
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.abs(U).max(),np.abs(V).max())<=1e6
print("replaced neuron",j,"row norm",np.linalg.norm(A[j]),"destination margin",margin[j])
print("ridge",ridge,"direction norm",np.linalg.norm(q),"gain",gain)
print("factor maxima",np.abs(U).max(),np.abs(V).max())
# Summary-only diagnostics; these do not change the constructed answer.
means=S["breed_means"];covs=S["breed_covs"]
print("breed-wise linear-template mean and standard deviation (not network evaluations)")
for breed in range(16):
    mean=float(q@(means[breed]-mb))
    sd=float(np.sqrt(max(0.0,q@covs[breed]@q)))
    print(breed,round(mean,4),round(sd,4))
