# WHY: Prepare fixed, quantized perturbations for EXECUTE-only robustness checks.
# This transforms inputs only; it does not run a network or alter any candidate.
import numpy as np, json
X=np.load("/work/calibration.npy")
C=np.load("/work/input_statistics.npz")["cov"]
rng=np.random.default_rng(20250303)
# One- and two-gray-level noise, attenuated on low-variance border pixels.
pixel_scale=np.minimum(1.0,np.sqrt(np.maximum(np.diag(C),0))/.25)
levels=np.where(np.arange(64)%2==0,1/16,2/16)
Y=X+rng.standard_normal(X.shape)*levels[:,None]*pixel_scale[None,:]
Y=np.rint(np.clip(Y,0,1)*16)/16
np.save("/work/stress_inputs.npy",Y)
np.save("/work/stress_levels.npy",levels)
for j in range(16):
    np.save(f"/work/stress_{j}.npy",Y[4*j:4*j+4])
print("Prepared 64 fixed stress inputs in 16 batches of four.")
print("RMS pixel perturbation:",float(np.sqrt(np.mean((Y-X)**2))))
