# WHY: Propagate magnitude and roundoff bounds over the whole box.
# These are bounds, not network evaluations at particular inputs.
import numpy as np
import json

S = np.load("/work/source_arrays.npz")
T = np.load("/work/answer.npz")
D = np.load("/work/design_bounds.npz")
u = 2.0**-53
def gamma(n):
    return n*u/(1-n*u)

def affine_roundoff(A, b, m, e):
    zm = np.abs(A) @ m + np.abs(b)
    ze = np.abs(A) @ e + gamma(2*A.shape[1]+2)*(
        np.abs(A) @ (m+e) + np.abs(b))
    return zm, ze

m0 = np.maximum(np.abs(S["box_lo"]), np.abs(S["box_hi"]))

# Source affine/ReLU/head roundoff.
m, e = m0, np.zeros(3)
for k in [1,2]:
    zm, e = affine_roundoff(S[f"src_W{k}"], S[f"src_b{k}"], m, e)
    m = D[f"h{k}hi"]
_, source_roundoff = affine_roundoff(S["src_V"], S["src_c"], m, e)

# Target roundoff. Basic operations use standard IEEE error bounds.
# A generous 64*u allowance covers near-zero sine-library rounding.
m, e = m0, np.zeros(3)
types = [1,5,3,2,4,4,3,3,5,6,5,4]
trace = []
for k, typ in enumerate(types, start=1):
    A = T["A7"] if k == 8 else T[f"A{k}"]
    zm, ze = affine_roundoff(A, T[f"b{k}"], m, e)
    actual_m = zm+ze
    if typ == 1:
        m, e = D["g1hi"], ze
    elif typ == 2:
        assert np.max(actual_m) < 0.5
        m, e = zm, ze  # floor(z/2+1/2)=0 throughout this range.
    elif typ == 3:
        assert np.max(actual_m) < 1e-8
        m = zm+zm**2
        e = (1+2*actual_m)*ze + 64*u*(actual_m+actual_m**2)
    elif typ == 4:
        assert np.max(actual_m) < 1e-8
        m, e = zm, ze+64*u*actual_m
    elif typ == 5:
        m, e = zm, ze+gamma(4)*actual_m
    elif typ == 6:
        n = len(zm)//2
        ma, mb = zm[:n], zm[n:]
        ea, eb = ze[:n], ze[n:]
        m = ma*mb
        e = ma*eb+mb*ea+ea*eb+u*(ma+ea)*(mb+eb)
    trace.append((k, float(np.max(m)), float(np.max(e))))
_, target_roundoff = affine_roundoff(T["V"], T["c"], m, e)

# Inflate the computed estimates to cover their own arithmetic rounding.
combined_bound = 1.001*(D["real_error"]+source_roundoff+target_roundoff)
print("source roundoff bound:", source_roundoff)
print("target roundoff bound:", target_roundoff)
print("combined absolute error bound:", combined_bound)
print("max bound / absolute tolerance:", np.max(combined_bound)/1e-5)
print("layer magnitude / roundoff-bound trace:", trace)
assert np.max(combined_bound) < 1e-5

with open("/work/design_report.json") as f:
    report = json.load(f)
report.update({
    "source_roundoff_bound": source_roundoff.tolist(),
    "target_roundoff_bound": target_roundoff.tolist(),
    "combined_error_bound": combined_bound.tolist()
})
with open("/work/design_report.json","w") as f:
    json.dump(report,f,indent=2)
