# WHY: Build the stated analytic concept-gate transformation from summary statistics and the weight-only routing solution; no network evaluation or data-fitting objective.
import numpy as np, hashlib

meas=np.load("/work/measurements.npz")
G0=meas["G"]; H0=meas["H"]
Ga=np.concatenate([
    np.load(f"/work/pass_{p}.npz")["source__features"]
    for p in range(4,43)
])
ids=np.r_[np.arange(36),np.load("/work/aug_ids.npy")]
G=np.concatenate([G0,Ga])
assert G.shape==(648,128) and ids.shape==(648,)

# Fixed common-mode normalization and unlabeled second moment.
m=np.ones(128,dtype=np.float64)/np.sqrt(128.)
intensity=G@m
assert np.all(intensity>0)
Z=G/intensity[:,None]
mu=Z.mean(axis=0)
centered=Z-mu
C=centered.T@centered/len(Z)
mu_t=Z[ids<4].mean(axis=0)
mu_b=Z[ids>=4].mean(axis=0)
d=mu_t-mu_b

# Apply inverse-square-root whitening ONCE to the measured displacement.
ridge=np.trace(C)/36.
eig,Q=np.linalg.eigh(C)
whitened=Q@((Q.T@d)/np.sqrt(np.maximum(eig,0.)+ridge))
key=whitened/(d@whitened)
midpoint=key@((mu_t+mu_b)/2.)
gate_direction=key-midpoint*m

A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
routing=np.load("/work/routing.npz")
J=routing["J"].astype(int); coef=routing["coef"]
assert len(J)<=4 and np.all(coef>0)
assert np.allclose((B-B.mean(axis=0))[:,J]@coef,[-1,0,0,1],atol=1e-10)

# Fixed norm-based scale: at the normalized target prototype and its
# mean intensity, the shared gate amplitude is twice this margin scale.
hidden_rms=np.sqrt(np.mean(np.sum(H0*H0,axis=1)))
margin_scale=hidden_rms*np.max(np.linalg.norm(B[3]-B[:3],axis=1))+np.max(np.abs(c[3]-c[:3]))
target_intensity=intensity[ids<4].mean()
gain=4.*margin_scale/target_intensity

U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((4,129),dtype=np.float64)
for k,j in enumerate(J):
    U[j,k]=1.
    V[k,:128]=coef[k]*gain*gate_direction-A[j]
    V[k,128]=-b[j]
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.abs(U).max(),np.abs(V).max())<=1e6
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design_summary.npz",
         mu_t=mu_t,mu_b=mu_b,C=C,ridge=ridge,key=key,
         gate_direction=gate_direction,margin_scale=margin_scale,
         gain=gain,J=J,coef=coef)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/answer.sha256","w").write(digest)

# Fixed diagnostic flip set, not used to select or alter the edit.
X=np.load("/work/images.npy")
flips=X[:,:,:,::-1].copy()
for k,start in enumerate(range(0,36,8)):
    np.save(f"/work/flips_{k}.npy",flips[start:start+8])

print("rows replaced:",J)
print("rank:",np.linalg.matrix_rank(U@V))
print("ridge:",ridge,"hidden RMS:",hidden_rms,"margin scale:",margin_scale,"gain:",gain)
print("max factor magnitude:",max(np.abs(U).max(),np.abs(V).max()))
print("answer SHA256:",digest)
