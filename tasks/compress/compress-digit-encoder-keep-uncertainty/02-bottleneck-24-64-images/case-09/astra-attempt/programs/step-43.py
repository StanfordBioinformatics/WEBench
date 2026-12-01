# WHY: Prepare stress-test inputs only; no network is evaluated and no candidate weights are changed.
import numpy as np, json
s=np.load("/work/source_arrays.npz")
t=np.load("/work/input_summaries.npz")
rng=np.random.default_rng(80324)
indices=rng.permutation(64)[:48]
std=np.sqrt(np.diag(t["covariance"]))
X=s["X_cal"][indices].copy()
# Independent pixel perturbations probe directions weakly represented by the small calibration covariance.
noise=rng.standard_normal(X.shape)*(0.35*std)
Y=np.round(16*np.clip(X+noise,0,1))/16
for j in range(3):
    np.save(f"/work/stress{j}.npy",Y[16*j:16*(j+1)])
np.savez("/work/stress_inputs.npz",X=Y,indices=indices)
print("Prepared",Y.shape,"stress inputs; mean squared perturbation",np.mean(np.sum((Y-X)**2,axis=1)))
print("Fixed candidates for comparison: c03_balanced_lowshrink, c04_balanced, c11_decodermetric")
