# WHY: Construct an affine moment-based calibration and analytically approximate uncertainty
# marginalization through tanh using weight Gram matrices, without evaluating any network.
import numpy as np

D=np.load("/work/source_arrays.npz")
H=np.load("/work/sensor_posterior_moments.npz")
B=H["B"]; R=H["residual_cov"]
W1=D["W1"]; W2=D["W2"]
# tanh(t) ~= erf(sqrt(pi)*t/2). Gaussian marginalization then rescales
# its argument by (1 + (pi/2)*variance)^(-1/2).
S=W1@W1.T
Sres=W1@R@W1.T
Smean=S-Sres
k=np.pi/2
scale1=1/np.sqrt(1+k*np.maximum(np.diag(Sres),0))

# Zero-centered erf covariance identity, used only on weight Gram matrices.
# The difference is the average unresolved first-layer covariance.
den=np.sqrt(np.outer(1+k*np.diag(S),1+k*np.diag(S)))
Ktotal=(2/np.pi)*np.arcsin(np.clip(k*S/den,-1,1))
Kmean=(2/np.pi)*np.arcsin(np.clip(k*Smean/den,-1,1))
Hres=(Ktotal-Kmean)
Hres=(Hres+Hres.T)/2
ev,U=np.linalg.eigh(Hres)
Hres=(U*np.maximum(ev,0))@U.T
var2=np.einsum("ij,jk,ik->i",W2,Hres,W2)
scale2=1/np.sqrt(1+k*np.maximum(var2,0))

names=("mu","P","W1","b1","W2","b2","W3","b3")
base={name:np.array(D[name],dtype=np.float64) for name in names}
base["mu"]=np.array(H["center"],dtype=np.float64)
base["P"]=np.array(D["P"]@B,dtype=np.float64)
np.savez("/work/affine_calibrated.npz",**base)

answer={name:a.copy() for name,a in base.items()}
answer["W1"]=scale1[:,None]*W1
answer["b1"]=scale1*D["b1"]
answer["W2"]=scale2[:,None]*W2
answer["b2"]=scale2*D["b2"]
np.savez("/work/answer.npz",**answer)
np.savez("/work/uncertainty_design.npz",
         scale1=scale1,scale2=scale2,hidden_residual_cov=Hres,
         first_preactivation_residual_cov=Sres)
print("Mean unresolved standardized-coordinate variance:",np.trace(R)/12)
print("First-layer softening: min/median/max",np.min(scale1),np.median(scale1),np.max(scale1))
print("Second-layer softening: min/median/max",np.min(scale2),np.median(scale2),np.max(scale2))
print("Affine calibration singular values",np.linalg.svd(B,compute_uv=False))
for name,a in answer.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6
    print(name,a.shape,"max magnitude",np.max(np.abs(a)))
print("Wrote /work/answer.npz. No network behavior or accuracy was evaluated.")
