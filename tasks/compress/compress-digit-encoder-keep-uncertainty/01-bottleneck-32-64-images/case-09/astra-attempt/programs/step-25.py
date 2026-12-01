# WHY: Analyze saved EXECUTE measurements and prepare fixed diagnostic inputs, without running a network or changing candidates.
import numpy as np, json
from scipy.ndimage import shift
z=np.load("/work/source_arrays.npz")
X=z["X_cal"]
src=np.load("/work/source_measurements.npz")
T,Y=src["outputs"],src["decoded"]
R0=np.sum((X-Y)**2,axis=1)
runs={"emp_aligned":[8,13,14,15],"shr_joint":[11,16,17,18],"shr_aligned":[12,19,20,21]}
report={}
for name,passes in runs.items():
    S=np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__outputs"] for p in passes])
    y=np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__decoded"] for p in passes])
    v=T[:,8:]-S[:,8:]
    K=np.sum(np.expm1(v)-v+(S[:,:8]-T[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
    dr=np.sum((X-y)**2,axis=1)-R0
    report[name]=dict(mean_K=float(K.mean()),mean_K_upper64=float(K.mean()+1.96*K.std(ddof=1)/8),
                      q95_K=float(np.quantile(K,.95)),max_K=float(K.max()),
                      deterministic_recon_relative=float(dr.mean()/R0.mean()),
                      deterministic_recon_upper64=float((dr.mean()+1.96*dr.std(ddof=1)/8)/R0.mean()),
                      mean_squared_decoded_change=float(np.mean(np.sum((y-Y)**2,axis=1))))
    np.savez(f"/work/measured_{name}.npz",outputs=S,decoded=y,K=K,dr=dr)
    print(name,report[name])
open("/work/calibration_report.json","w").write(json.dumps(report,indent=2))
# Fixed input-only robustness probes, not new source data and not fitting examples.
rng=np.random.default_rng(1827)
stress=np.empty_like(X)
offsets=[(.25,0),(-.25,0),(0,.25),(0,-.25)]
for i in range(32):
    stress[i]=np.rint(16*shift(X[i].reshape(8,8),offsets[i%4],
                            order=1,mode="constant",cval=0,prefilter=False)).reshape(-1)/16
# Perturb only pixels with nonzero calibration variance, with fixed quantized noise.
active=(X.std(axis=0)>0.02)
noise=rng.integers(-2,3,size=(32,64))*active
stress[32:]=np.clip(X[32:]+noise/16,0,1)
np.save("/work/stress_inputs.npy",stress)
for j in range(4):
    np.save(f"/work/stress{j}.npy",stress[16*j:16*(j+1)])
print("Stress inputs saved: 32 quarter-pixel translations and 32 bounded pixel perturbations.")
