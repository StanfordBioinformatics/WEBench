# WHY: Construct the final 3x3 weights from the analytic projection and verify kernel-space constraints.
import sys, json
sys.path.insert(0, "/work")
from kernel_metrics import POS, KEEP
import numpy as np

z = np.load("/work/source_weights.npz")
m = np.load("/work/conversion_metric.npz")
w = z["conv1_w"].reshape(32,3,15)
R, C = m["R"], m["C"]
P, D = m["projection"], m["dc"]
E, EP, ED = m["source_energy"], m["projection_energy"], m["dc_energy"]
assert np.all(E > ED) and np.all(EP > ED)
gain = np.sqrt((E-ED)/(EP-ED))
target = D + gain[:,None,None]*(P-D)
target = np.ascontiguousarray(target.reshape(32,3,3,3),dtype=np.float64)
bias = np.array(z["conv1_b"],dtype=np.float64,copy=True)
assert np.all(np.isfinite(target)) and np.max(np.abs(target)) <= 1e6
assert np.all(np.isfinite(bias)) and np.max(np.abs(bias)) <= 1e6
np.savez("/work/answer.npz",conv1_w=target,conv1_b=bias)

def energy(a):
    return np.einsum("oci,cd,ij,odj->o",a,C,R,a,optimize=True)

def embedded(a):
    b = np.zeros_like(w)
    b[:,:,KEEP] = a.reshape(32,3,9)
    return b

cropped = w[:,:,KEEP]
folded = z["conv1_w"][:,:,:,1:4].copy()
folded[:,:,:,0] += z["conv1_w"][:,:,:,0]
folded[:,:,:,2] += z["conv1_w"][:,:,:,4]
stats = {}
for name,a in [("centre_crop",cropped),("nearest_column_fold",folded),
               ("sum_preserving_projection",P),("final_energy_corrected",target)]:
    b = embedded(a)
    eb = energy(b)
    err = energy(w-b)
    cross = np.einsum("oci,cd,ij,odj->o",w,C,R,b,optimize=True)
    cosine = cross/np.sqrt(E*eb)
    stats[name] = {
        "mean_relative_squared_kernel_error":float(np.mean(err/E)),
        "median_metric_cosine":float(np.median(cosine)),
        "metric_cosine_range":[float(cosine.min()),float(cosine.max())],
        "energy_ratio_range":[float((eb/E).min()),float((eb/E).max())]
    }
    print(name,stats[name])

dc_error = np.max(np.abs(target.sum(axis=(2,3))-z["conv1_w"].sum(axis=(2,3))))
energy_error = np.max(np.abs(energy(embedded(target))/E-1))
print("DC-sum max absolute error:",dc_error)
print("Metric-energy max relative error:",energy_error)
print("Bias unchanged:",np.array_equal(bias,z["conv1_b"]))
print("Weight shape/dtype:",target.shape,target.dtype)
print("Weight maximum absolute value:",np.max(np.abs(target)))
print("Correction gain range:",gain.min(),gain.max())

design = {
    "method":"Padding-aware low-frequency kernel projection, channel-wise DC constrained, with per-filter metric-energy preservation.",
    "bias":"unchanged",
    "metric":"Average of three weights-only, folded-BN norm-balance spectral metrics; no network evaluations.",
    "formula":"target = D + sqrt((E_source-E_D)/(E_projection-E_D)) * (projection-D)",
    "dc_error":float(dc_error), "relative_energy_error":float(energy_error),
    "weight_metrics":stats,
    "behavioral_tests":"None; no photographs supplied and no EXECUTE passes used."
}
with open("/work/design.json","w") as f:
    json.dump(design,f,indent=2)
