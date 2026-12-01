# WHY: Write the stated moment-based adaptation and analytic uncertainty corrections in the required network format.
import numpy as np
s=np.load("/work/source.npz")
p=np.load("/work/calibration_moments.npz")
u=np.load("/work/uncertainty_correction.npz")
answer={k:np.array(s[k],dtype=np.float64,copy=True)
        for k in ("mu","P","W1","b1","W2","b2","W3","b3")}
answer["mu"]=np.array(p["mean"],dtype=np.float64)
answer["P"]=np.array(p["L"],dtype=np.float64)
answer["W1"]*=u["scale1"][:,None]
answer["b1"]*=u["scale1"]
answer["W2"]*=u["scale2"][:,None]
answer["b2"]*=u["scale2"]
for key,a in answer.items():
    assert a.dtype==np.float64
    assert np.isfinite(a).all() and np.max(np.abs(a))<=1e6
    print(key,a.shape,"maximum magnitude",np.max(np.abs(a)))
np.savez("/work/answer.npz",**answer)
np.save("/work/check_inputs.npy",np.load("/work/evidence.npz")["deploy_x"])
print("Wrote /work/answer.npz")
