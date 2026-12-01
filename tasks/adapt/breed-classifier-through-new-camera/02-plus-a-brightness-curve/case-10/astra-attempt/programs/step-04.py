# WHY: Build the analytically specified camera correction using only camera equations,
# source weights, and convolution-padding geometry; no examples or network outputs are used.
import numpy as np
S = np.load("/work/source_arrays.npz")
names = [f"conv{i}_{suffix}" for i in range(1,7) for suffix in ("w","b")]
names += ["attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
out = {k: np.array(S[k], dtype=np.float64, copy=True) for k in names}

A = S["cam_gain"][0] * S["cam_mix"]
Ai = np.linalg.inv(A)
g = S["cam_gamma"]
r = A.sum(axis=1)

# t is standardized camera intensity; z=A*x is standardized mixed intensity.
# The exact inverse response is z_c=2*((1+t_c/2)**(1/g_c)-1).
tlo = 2*((1-r)**g-1)
thi = 2*((1+r)**g-1)
m = 4*r/(thi-tlo)
bsec = -2*r-m*tlo
tcrit = 2*((m*g)**(g/(1-g))-1)
assert np.all((tlo <= tcrit) & (tcrit <= thi))
zcrit = 2*((1+tcrit/2)**(1/g)-1)
err = (m*tcrit+bsec-zcrit)/2
b = bsec-err

T = Ai @ np.diag(m)
d = Ai @ b
K = out["conv1_w"].copy()
out["conv1_w"] = np.einsum("oihw,ij->ojhw", K, T)

# Mean valid area of each kernel tap, over the 32x32 conv1 output.
vh = np.array([31/32, 1, 1], dtype=np.float64)
vw = np.array([31/32, 31/32, 1, 1, 31/32], dtype=np.float64)
valid_fraction = vh[:,None] * vw[None,:]
bias_interior = np.einsum("oihw,i->o", K, d)
bias_shift = np.einsum("oihw,i,hw->o", K, d, valid_fraction)
out["conv1_b"] += bias_shift

for k, v in out.items():
    assert v.dtype == np.float64 and v.shape == S[k].shape
    assert np.isfinite(v).all() and np.max(np.abs(v)) <= 1e6
for k in names:
    if k not in ("conv1_w","conv1_b"):
        assert np.array_equal(out[k], S[k])
np.savez("/work/answer.npz", **out)
np.savez("/work/correction_design.npz", T=T, d=d, slope=m, intercept=b,
         mixed_error_bound=err, valid_fraction=valid_fraction)

# Verify the linear weight change by reversing it algebraically.
K_recovered = np.einsum("ojhw,ji->oihw", out["conv1_w"], np.linalg.inv(T))
print("Camera inverse linear map:\n", T)
print("Camera inverse offset:", d)
print("Certified RGB pixel error bounds:", np.abs(Ai) @ err / 4)
print("Maximum linear weight-identity error:", np.max(np.abs(K_recovered-K)))
print("Maximum padding-mean bias adjustment:", np.max(np.abs(bias_shift-bias_interior)))
print("Changed arrays:", [k for k in names if not np.array_equal(out[k], S[k])])
print("Saved /work/answer.npz with", len(out), "arrays.")
