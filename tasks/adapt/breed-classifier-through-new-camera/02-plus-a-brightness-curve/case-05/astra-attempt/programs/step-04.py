# WHY: Compute closed-form moments of the camera response and its affine inverse approximation; this does not evaluate or fit a neural network.
import numpy as np
d = np.load("/work/source_arrays.npz")
a = np.load("/work/camera_analysis.npz")
s, gam, A = a["row_sums"], a["gamma"], a["A"]

def moment(k):
    return ((1+s)**(k+1)-(1-s)**(k+1))/(2*s*(k+1))

mg = moment(gam)
mt = 2*(mg-1)
vt = 4*(moment(2*gam)-mg**2)
czt = 4*(moment(gam+1)-mg)
sl = czt/vt
it = -sl*mt
mse = 4*s*s/3 - czt*czt/vt
print("Closed-form inverse slopes:", sl)
print("Closed-form inverse intercepts:", it)
print("Channel RMS approximation error:", np.sqrt(np.maximum(mse,0)))
print("Implied RGB offset:", np.linalg.solve(A,it))
print("Difference from minimax slopes:", sl-a["slope"])

# These are scalar camera-curve errors, not network outputs or activations.
for name, slope, intercept in [
    ("mid-grey tangent",1/gam,np.zeros(3)),
    ("full-range minimax",a["slope"],a["intercept"]),
    ("closed-form moment approximation",sl,it)]:
    lo,hi = a["lo"],a["hi"]
    ts = np.clip(2*((slope*gam)**(gam/(1-gam))-1),lo,hi)
    def err(t):
        return slope*t+intercept-2*((1+t/2)**(1/gam)-1)
    errors = np.stack([err(lo),err(hi),err(ts)])
    print(name, "error intervals:", np.stack([errors.min(0),errors.max(0)],axis=1))
    print("  scalar-equation mean-square error:",
          4*s*s/3 + slope*slope*vt - 2*slope*czt + (slope*mt+intercept)**2)
np.savez("/work/camera_moment_approximation.npz", slope=sl, intercept=it,
         channel_mse=mse)
