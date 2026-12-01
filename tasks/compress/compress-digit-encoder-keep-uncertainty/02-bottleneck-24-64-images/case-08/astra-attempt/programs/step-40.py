# WHY: Correct image-generation boundary handling before any stress-test EXECUTE calls.
import numpy as np
from scipy.ndimage import shift
X=np.load("/work/source_arrays.npz")["X_cal"][np.load("/work/calibration_order.npy")]
rng=np.random.default_rng(202607)
aug=[]
for x in X:
    im=x.reshape(8,8)
    offsets=rng.uniform(-.25,.25,size=2)
    moved=shift(im,offsets,order=1,mode="grid-constant",cval=0.0,prefilter=False)
    perturb=rng.choice([-1.,0.,1.],size=(8,8),p=[.2,.6,.2])/16
    perturbed=moved+perturb*(moved>0.01)
    aug.append(np.round(np.clip(perturbed,0,1)*16).ravel()/16)
aug=np.asarray(aug)
np.save("/work/stress_inputs.npy",aug)
for s in range(0,64,16):
    np.save(f"/work/stress_{s:02d}_{s+16:02d}.npy",aug[s:s+16])
print("Corrected stress perturbation RMS:",np.sqrt(np.mean((aug-X)**2)))
