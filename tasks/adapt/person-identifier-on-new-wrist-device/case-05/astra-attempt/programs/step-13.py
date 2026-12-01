# WHY: Certify conservative output bounds over |x_i| <= 100 and verify the saved weight transformation.
import numpy as np, hashlib
a=np.load("/work/answer.npz")
s=np.load("/work/source.npz")
m=np.load("/work/input_correction.npz")
# Interval upper bounds over the entire input box, not network evaluation at inputs.
h1_upper=np.maximum(0.0,100.0*np.abs(a["W1"]).sum(axis=1)+a["b1"])
h2_upper=np.maximum(0.0,np.abs(a["W2"])@h1_upper+a["b2"])
logit_abs_upper=np.abs(a["W3"])@h2_upper+np.abs(a["b3"])
print("Conservative absolute-logit bounds:",logit_abs_upper)
print("All bounds finite:",np.isfinite(logit_abs_upper).all())
print("Affine-fold W1 residual:",np.max(np.abs(a["W1"]-s["W1"]@m["A"])))
print("Affine-fold b1 residual:",np.max(np.abs(a["b1"]-(s["b1"]+s["W1"]@m["c"]))))
print("Schema:",{k:(a[k].shape,str(a[k].dtype)) for k in a.files})
with open("/work/answer.npz","rb") as f:
    print("Unchanged answer SHA256:",hashlib.sha256(f.read()).hexdigest())
