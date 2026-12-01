# WHY: Write an analytic moment-based adaptation, without fitting network behavior.
# L maps deployment moments to estimated source-standardized coordinates.
# The row scaling approximates Gaussian uncertainty averaging through tanh.
import numpy as np

D=np.load("/work/source.npz")
T=np.load("/work/sensor_posterior.npz")
names=("mu","P","W1","b1","W2","b2","W3","b3")
out={k:np.array(D[k],dtype=np.float64,copy=True) for k in names}
L=T["L"]; R=T["R"]
v=np.einsum("ij,jk,ik->i",D["W1"],R,D["W1"])
attenuation=1/np.sqrt(1+(np.pi/2)*np.maximum(v,0))
out["mu"]=np.array(T["mbar"],dtype=np.float64)
out["P"]=np.array(L,dtype=np.float64)
out["W1"]=np.array(attenuation[:,None]*D["W1"],dtype=np.float64)
out["b1"]=np.array(attenuation*D["b1"],dtype=np.float64)

for name,a in out.items():
    assert a.shape==D[name].shape
    assert a.dtype==np.float64 and np.all(np.isfinite(a))
    assert np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**out)
np.save("/work/deploy_inputs.npy",D["deploy_x"])

H=np.linalg.inv(D["P"])
print("Moment equation residual:",
      np.linalg.norm(L@T["predcov"]-H@T["EA"].T))
print("Residual covariance eigenvalue range:",np.linalg.eigvalsh(R)[[0,-1]])
print("First-layer attenuation range:",attenuation.min(),attenuation.max())
print("Maximum submitted magnitude:",max(np.max(np.abs(a)) for a in out.values()))
print("Saved /work/answer.npz")
