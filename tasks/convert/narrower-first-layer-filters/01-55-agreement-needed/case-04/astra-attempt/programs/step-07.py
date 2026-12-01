# WHY: FINALIZE — construct the submitted layer solely from weights and analytic metrics.
# No images, network outputs, activations, or behavioral scores are used.
import numpy as np
z=np.load("/work/source_weights.npz")
fit=np.load("/work/spectral_metric_fits.npz")
paths=np.load("/work/downstream_weight_paths.npz")["paths"]
A=z["conv1_w"].reshape(32,45)
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
inside=np.flatnonzero(np.abs(coords[:,1])<=1)
idx=np.concatenate([15*c+inside for c in range(3)])
D=np.kron(np.eye(3),np.ones((15,1)))
Dt=D[idx]
dc=A@D
valid=fit["valid"]
mu=fit["mu"]
mu_flat=np.repeat(mu,15)

# Average two blur assumptions, each with and without padding in the
# preceding weight-normalization inference.
Cstationary=np.zeros((45,45))
for j in [0,2,4,6]:
    alpha,kappa,blur,rho,scale=fit["theta"][j]
    K=scale*((1-rho)*np.eye(3)+rho*np.ones((3,3)))
    Cstationary+=np.kron(K,fit["S"][j])/4

B=np.empty((32,27))
bias=np.empty(32)
stats=[]
for i in range(32):
    p=paths[i].ravel()
    p=p/p.sum()
    m=p@valid
    M=valid.T@(p[:,None]*valid)
    mean=mu_flat*np.tile(m,3)
    C=Cstationary*np.tile(M,(3,3))
    C+=np.outer(mu_flat,mu_flat)*np.tile(M-np.outer(m,m),(3,3))
    Ct=C[np.ix_(idx,idx)]
    invD=np.linalg.solve(Ct,Dt)
    Ginv=np.linalg.inv(Dt.T@invD)
    projected=np.linalg.solve(Ct,C[idx]@A[i])
    projected+=(dc[i]-projected@Dt)@Ginv@invD.T
    base=dc[i]@Ginv@invD.T
    detail=projected-base
    source_energy=A[i]@C@A[i]
    base_energy=base@Ct@base
    detail_energy=detail@Ct@detail
    assert source_energy>base_energy and detail_energy>0
    gain=np.sqrt((source_energy-base_energy)/detail_energy)
    B[i]=base+gain*detail
    bias[i]=z["conv1_b"][i]+A[i]@mean-B[i]@mean[idx]
    target_energy=B[i]@Ct@B[i]
    cross=A[i]@C[:,idx]@B[i]
    error=(source_energy+target_energy-2*cross)/source_energy
    correlation=cross/np.sqrt(source_energy*target_energy)
    stats.append([source_energy,target_energy,gain,error,correlation])

new_w=np.asarray(B.reshape(32,3,3,3),dtype=np.float64)
new_b=np.asarray(bias,dtype=np.float64)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(),np.abs(new_b).max())<=1e6
np.savez("/work/answer.npz",conv1_w=new_w,conv1_b=new_b)
stats=np.asarray(stats)
np.savez("/work/final_weight_diagnostics.npz",statistics=stats,
         dc_error=new_w.sum(axis=(2,3))-dc,bias_change=new_b-z["conv1_b"],
         stationary_metric=Cstationary)
print("Written /work/answer.npz")
print("Shapes/dtypes:",new_w.shape,new_w.dtype,new_b.shape,new_b.dtype)
print("Maximum absolute entry:",max(np.abs(new_w).max(),np.abs(new_b).max()))
print("Maximum RGB DC-gain error:",np.max(np.abs(new_w.sum(axis=(2,3))-dc)))
print("Maximum relative metric-energy error:",np.max(np.abs(stats[:,1]/stats[:,0]-1)))
print("Mean normalized quadratic kernel error:",stats[:,3].mean())
print("Mean/minimum metric correlation:",stats[:,4].mean(),stats[:,4].min())
print("Non-DC gains:",np.round(stats[:,2],4))
print("Bias changes:",np.round(new_b-z["conv1_b"],5))
print("No behavioral or photographic tests were run.")
