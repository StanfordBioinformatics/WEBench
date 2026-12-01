# WHY: Build the final first layer using the stated sum- and metric-norm-preserving projection.
import numpy as np
import json
z=np.load("/work/source_weights.npz")
m=np.load("/work/final_metric.npz")
source=z["conv1_w"].astype(np.float64)
w=source.reshape(32,3,15)
C=m["C"]
Q=m["Q"]
P=m["P"]
anchor=m["anchor"]
rho=float(m["rho"])
factors=m["factors"]
projected=np.einsum("ij,ocj->oci",P,w)
base=w.sum(axis=2)[:,:,None]*anchor[None,None,:]
converted=base+factors[:,None,None]*(projected-base)
answer=converted.reshape(32,3,3,3).astype(np.float64)
bias=z["conv1_b"].astype(np.float64).copy()
assert answer.shape==(32,3,3,3)
assert bias.shape==(32,)
assert np.isfinite(answer).all() and np.isfinite(bias).all()
assert max(np.max(np.abs(answer)),np.max(np.abs(bias)))<=1e6
np.savez("/work/answer.npz",conv1_w=answer,conv1_b=bias)

def inner(a,b,M):
    return ((1-rho)*np.einsum("oci,ij,ocj->o",a,M,b)
           +rho*np.einsum("oi,ij,oj->o",a.sum(axis=1),M,b.sum(axis=1)))
sel=np.array([1,2,3,6,7,8,11,12,13])
es=inner(w,w,C)
outweight=np.sum(z["conv2_w"]**2,axis=(0,2,3))
crop=source[:,:,:,1:4].copy()
fold=crop.copy()
fold[:,:,:,0]+=source[:,:,:,0]
fold[:,:,:,-1]+=source[:,:,:,-1]
report={}
for name,candidate in [("central_crop",crop),("adjacent_column_fold",fold),
                       ("submitted_projection",answer)]:
    embedded=np.zeros_like(w)
    embedded[:,:,sel]=candidate.reshape(32,3,9)
    ec=inner(embedded,embedded,C)
    cross=inner(w,embedded,C)
    cosine=cross/np.sqrt(es*ec)
    diff=w-embedded
    error=inner(diff,diff,C)
    stats={
        "median_kernel_cosine":float(np.median(cosine)),
        "minimum_kernel_cosine":float(cosine.min()),
        "conv2_weighted_relative_squared_kernel_error":
            float(np.sum(outweight*error)/np.sum(outweight*es)),
        "maximum_relative_metric_norm_error":float(np.max(np.abs(np.sqrt(ec/es)-1)))
    }
    report[name]=stats
    print(name,stats)
sum_error=float(np.max(np.abs(answer.sum(axis=(2,3))-source.sum(axis=(2,3)))))
print("Maximum RGB-sum preservation error:",sum_error)
print("Bias identical:",np.array_equal(bias,z["conv1_b"]))
print("Saved shapes and dtypes:",answer.shape,answer.dtype,bias.shape,bias.dtype)
print("Maximum absolute submitted weight:",np.max(np.abs(answer)))
report["sum_error"]=sum_error
report["execute_passes_used"]=0
report["design"]="Padding-aware spectral kernel projection with RGB-sum and metric-norm preservation; unchanged biases."
with open("/work/design_diagnostics.json","w") as f:
    json.dump(report,f,indent=2)
