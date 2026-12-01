# WHY: Write the selected analytic first-layer conversion and verify its coefficient-level invariants.
import sys, json, numpy as np
sys.path.insert(0,"/work")
from kernel_design import project, color_energy

D=np.load("/work/design_metrics.npz")
K=np.asarray(D["Kpad"],dtype=np.float64)
keep=np.asarray(D["keep"],dtype=int)
rho=float(D["rho"])
w=np.asarray(W["conv1_w"],dtype=np.float64).reshape(32,3,15)
P,z=project(K)
A=K[np.ix_(keep,keep)]
q=w@P.T
dc=w.sum(axis=2)[:,:,None]*z[None,None,:]
r=q-dc
source_energy=color_energy(w,K,rho)
dc_energy=color_energy(dc,A,rho)
contrast_energy=color_energy(r,A,rho)
assert np.all(source_energy>dc_energy)
assert np.all(contrast_energy>0)
gain=np.sqrt((source_energy-dc_energy)/contrast_energy)
out=dc+gain[:,None,None]*r

new_w=np.ascontiguousarray(out.reshape(32,3,3,3),dtype=np.float64)
new_b=np.array(W["conv1_b"],dtype=np.float64,copy=True)
assert new_w.shape==(32,3,3,3) and new_b.shape==(32,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.max(np.abs(new_w)),np.max(np.abs(new_b)))<=1e6
np.savez("/work/answer.npz",conv1_w=new_w,conv1_b=new_b)

embedded=np.zeros_like(w)
embedded[:,:,keep]=out
err=color_energy(w-embedded,K,rho)
new_energy=color_energy(out,A,rho)
report={
    "design":"DC-preserving, padding-aware multiscale kernel projection with contrast-norm restoration",
    "spectral_exponent":2.2,
    "smoothing_width":0.4,
    "rgb_metric_coupling":rho,
    "relative_kernel_metric_error":float(err.sum()/source_energy.sum()),
    "maximum_RGB_sum_error":float(np.max(np.abs(out.sum(2)-w.sum(2)))),
    "maximum_relative_metric_energy_error":float(np.max(np.abs(new_energy/source_energy-1))),
    "maximum_float32_RGB_sum_error":float(np.max(np.abs(
        new_w.astype(np.float32).astype(np.float64).sum((2,3))-w.sum(2)))),
    "bias_unchanged":bool(np.array_equal(new_b,W["conv1_b"])),
    "maximum_absolute_weight":float(np.max(np.abs(new_w))),
    "network_execution_passes_used":0
}
with open("/work/design_report.json","w") as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
with np.load("/work/answer.npz") as f:
    print("Submission:",[(k,f[k].shape,str(f[k].dtype)) for k in f.files])
