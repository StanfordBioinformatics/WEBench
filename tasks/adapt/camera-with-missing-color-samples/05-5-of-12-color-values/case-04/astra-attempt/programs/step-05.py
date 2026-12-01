# WHY: Build the final covariance-normalized camera projection analytically.
# Only conv1_w and bn1_mean change; no network or example is evaluated.
import numpy as np
D=np.load("/work/source_arrays.npz")
P=np.load("/work/patch_moments.npz")
R=np.load("/work/reconstruction.npz")
F=D["conv1_w"].reshape(96,12)
S=P["Sigma"]; mu=P["mu"]
A=R["A"]; K=R["K"]
d=2*(A@np.ones(12)-np.ones(12))
camera_mean=A@mu+d
G=F@K
source_norm2=np.einsum("oi,ij,oj->o",F,S,F)
projected=G@A
projected_norm2=np.einsum("oi,ij,oj->o",projected,S,projected)
scale=np.sqrt(source_norm2/projected_norm2)
G=scale[:,None]*G
offset=F@mu-G@camera_mean
answer={k:np.array(D[k],dtype=np.float64) for k in D.files if k!="cam_resp"}
answer["conv1_w"]=G.reshape(96,3,2,2)
answer["bn1_mean"]=D["bn1_mean"]-offset

# Verify coefficient-level moment identities, not outputs for sampled inputs.
effective=G@A
new_norm2=np.einsum("oi,ij,oj->o",effective,S,effective)
mean_identity=G@camera_mean+offset-F@mu
print("normalization scale range:",scale.min(),scale.max())
print("maximum relative covariance-norm discrepancy:",
      np.max(np.abs(new_norm2/source_norm2-1)))
print("maximum affine-centering discrepancy:",np.max(np.abs(mean_identity)))
print("changed arrays:",[k for k in answer if not np.array_equal(answer[k],D[k])])
assert len(answer)==35
for k,v in answer.items():
    assert v.shape==D[k].shape and v.dtype==np.float64
    assert np.all(np.isfinite(v)) and np.max(np.abs(v))<=1e6
    if k.endswith("_var"):
        assert np.all(v>=0)
np.savez("/work/answer.npz",**answer)
print("saved /work/answer.npz")
