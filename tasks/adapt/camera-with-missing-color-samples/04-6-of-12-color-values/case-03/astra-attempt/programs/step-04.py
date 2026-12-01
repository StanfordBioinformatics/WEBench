# WHY: Build the final network by composing conv1 with the analytic camera
# decoder and recalibrating BN1 from weight-derived moments only.
import numpy as np
D=np.load("/work/source_arrays.npz")
P=np.load("/work/camera_reconstruction.npz")
out={k:np.array(D[k],dtype=np.float64,copy=True)
     for k in D.files if k!="cam_resp"}
A=D["conv1_w"].reshape(96,12)
R=P["decoder"]
M=P["camera_matrix"]
S=P["covariance"]
mu=P["mean"]
offset=P["offset"]
Ap=A@R
old_var=np.einsum("oi,ij,oj->o",A,S,A)
camera_cov=M@S@M.T
new_var=np.einsum("oi,ij,oj->o",Ap,camera_cov,Ap)
eps=1e-5
out["conv1_w"]=Ap.reshape(96,3,2,2)
out["bn1_mean"]=D["bn1_mean"]-A@offset
out["bn1_var"]=(D["bn1_var"]+eps)*(new_var/old_var)-eps
assert np.all(out["bn1_var"]>=0)
assert len(out)==35
for k,v in out.items():
    assert v.shape==D[k].shape and v.dtype==np.float64
    assert np.all(np.isfinite(v)) and np.max(np.abs(v))<=1e6
np.savez("/work/answer.npz",**out)
# Coefficient/covariance identities, not evaluations on images.
d=2*(M@np.ones(12)-np.ones(12))
mean_error=(Ap@(M@mu+d)-out["bn1_mean"])-(A@mu-D["bn1_mean"])
variance_error=(new_var/(out["bn1_var"]+eps)
                -old_var/(D["bn1_var"]+eps))
print("Saved /work/answer.npz with",len(out),"arrays.")
print("Camera-consistency coefficient error:",np.max(np.abs(M@R@M-M)))
print("First-layer centered-moment identity error:",np.max(np.abs(mean_error)))
print("First-layer normalized-variance identity error:",np.max(np.abs(variance_error)))
print("New conv1 maximum magnitude:",np.max(np.abs(out["conv1_w"])))
print("New BN1 variance range:",out["bn1_var"].min(),out["bn1_var"].max())
print("Changed arrays:",[k for k in out if not np.array_equal(out[k],D[k])])
