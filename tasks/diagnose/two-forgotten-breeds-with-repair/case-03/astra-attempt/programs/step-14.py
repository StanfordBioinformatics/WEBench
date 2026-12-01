# WHY: Write the stated weight-derived bias repair and bound numerical magnitudes
# over the entire allowed input box, without evaluating any particular input.
import numpy as np
import json
E=np.load("/work/bias_correction_estimates.npz")
correction=.25*(
    E["contrast_1.0_full"]+E["nearest_1.0_full"]+
    E["contrast_1.0_two-template"]+E["nearest_1.0_two-template"]
)
victims=np.array([2,5])
mask=np.zeros(12,dtype=np.float64)
mask[victims]=1.
fc2_w=np.array(W["fc2_w"],dtype=np.float64,copy=True)
fc2_b=np.array(W["fc2_b"],dtype=np.float64,copy=True)
fc2_b[victims]+=correction[victims]
np.savez("/work/answer.npz",mask=mask,fc2_w=fc2_w,fc2_b=fc2_b)
assert np.array_equal(fc2_w,W["fc2_w"])
assert np.isfinite(fc2_w).all() and np.isfinite(fc2_b).all()
print("Mask:",mask)
print("Bias increments:",fc2_b-W["fc2_b"])
print("File keys:",np.load("/work/answer.npz").files)

# Global interval upper bounds: all post-ReLU channel lower bounds are relaxed to 0.
u=np.maximum(0,W["conv1_b"]+100*np.abs(W["conv1_w"]).sum(axis=(1,2,3)))
bounds={"conv1":float(u.max())}
def upper(layer,u,groups=1):
    w=W[f"conv{layer}_w"]; b=W[f"conv{layer}_b"]
    p=np.maximum(w,0).sum(axis=(2,3))
    z=np.empty(w.shape[0])
    no=w.shape[0]//groups; ni=w.shape[1]
    for g in range(groups):
        z[g*no:(g+1)*no]=p[g*no:(g+1)*no]@u[g*ni:(g+1)*ni]+b[g*no:(g+1)*no]
    return z
for layer in [2,3]:
    u=np.maximum(0,upper(layer,u))
    bounds[f"conv{layer}"]=float(u.max())
# Max-pooling cannot increase the per-channel global upper bound.
u=np.maximum(0,u+upper(4,u,4))
bounds["conv4_residual"]=float(u.max())
for layer in [5,6]:
    u=np.maximum(0,upper(layer,u))
    bounds[f"conv{layer}"]=float(u.max())
# Attention pooling is a convex combination of spatial feature vectors.
hu=np.maximum(0,np.maximum(W["fc1_w"],0)@u+W["fc1_b"])
lo=np.minimum(fc2_w,0)@hu+fc2_b
hi=np.maximum(fc2_w,0)@hu+fc2_b
bounds["fc1"]=float(hu.max())
bounds["absolute_logits"]=float(max(np.abs(lo).max(),np.abs(hi).max()))
print("Conservative full-domain magnitude bounds:",bounds)
assert bounds["absolute_logits"] < np.finfo(np.float32).max/100
with open("/work/design_summary.json","w") as f:
    json.dump({"hypothesized_victims":[2,5],
               "bias_increments":(fc2_b-W["fc2_b"]).tolist(),
               "fc2_w_unchanged":True,
               "photograph_accuracy_tested":False,
               "interval_magnitude_bounds":bounds},f,indent=2)
