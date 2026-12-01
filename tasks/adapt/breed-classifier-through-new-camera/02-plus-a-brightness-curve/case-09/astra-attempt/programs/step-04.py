# WHY: Construct an analytic inverse-camera approximation from endpoint integrals,
# fold it into conv1, and preserve all other source weights. No network is evaluated.
import numpy as np

z = np.load("/work/supplied.npz")
ca = np.load("/work/camera_analysis.npz")
A = ca["A"]
Ai = np.linalg.inv(A)
r = 1.0 / z["cam_gamma"]
L, H = ca["lower"], ca["upper"]
width = H-L
mid = (H+L)/2
half = width/2
qL, qH = 1+L/2, 1+H/2

# Exact integrals of F(t)=2*((1+t/2)**r-1) and t*F(t).
I0 = 4*(qH**(r+1)-qL**(r+1))/(r+1) - 2*width
def primitive_tF(q):
    return 8*(q**(r+2)/(r+2) - q**(r+1)/(r+1) - q*q/2 + q)
I1 = primitive_tF(qH)-primitive_tF(qL)
slopes = (I1-mid*I0)/(width*half**2/3)
offsets = I0/width-slopes*mid

M = Ai @ np.diag(slopes)
d = Ai @ offsets
names = [f"conv{i}_{s}" for i in range(1,7) for s in ("w","b")]
names += ["attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b"]
out = {k: np.array(z[k], dtype=np.float64, copy=True) for k in names}
old_w = out["conv1_w"].copy()
out["conv1_w"] = np.einsum("oihw,ic->ochw", old_w, M)

# Fraction of conv1 output positions at which each kernel tap is valid.
centres = 2*np.arange(32)
hc = np.array([np.mean((centres+j >= 0) & (centres+j < 64))
               for j in (-1,0,1)])
wc = np.array([np.mean((centres+j >= 0) & (centres+j < 64))
               for j in (-2,-1,0,1,2)])
coverage = hc[:,None]*wc[None,:]
bias_delta = np.einsum("oihw,i,hw->o", old_w, d, coverage)
out["conv1_b"] += bias_delta

# Exact extrema of the scalar approximation errors on their valid intervals.
critical = np.clip(2*((slopes/r)**(1/(r-1))-1), L, H)
points = np.stack([L, critical, H])
errors = slopes*points+offsets-2*((1+points/2)**r-1)
max_errors = np.max(np.abs(errors), axis=0)

assert set(out) == set(names)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           and np.max(np.abs(a)) <= 1e6 for a in out.values())
assert all(np.array_equal(out[k], z[k]) for k in names
           if k not in ("conv1_w", "conv1_b"))
np.savez("/work/answer.npz", **out)
np.savez("/work/design_details.npz", slopes=slopes, offsets=offsets,
         input_matrix=M, input_offset=d, padding_coverage=coverage,
         scalar_error_bounds=max_errors)

print("Inverse-response slopes:", slopes)
print("Inverse-response offsets:", offsets)
print("Standardised RGB offset:", d)
print("Scalar inverse-error bounds:", max_errors)
print("Conservative RGB intensity-error bounds:", np.abs(Ai) @ max_errors / 4)
print("Bias-change range:", bias_delta.min(), bias_delta.max())
print("Largest submitted magnitude:", max(np.max(np.abs(a)) for a in out.values()))
print("Saved /work/answer.npz; 15 arrays unchanged.")
