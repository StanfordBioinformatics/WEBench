# WHY: Summarize existing EXECUTE measurements only; do not run or fit a network.
import numpy as np
max_abs=0.0; max_scaled=0.0; count=0
for j in range(1,7):
    D=np.load(f"/work/pass_{j}.npz")
    print("pass",j,"keys",D.files)
    source=D["source__outputs"]; target=D["answer__outputs"]
    delta=np.abs(target-source)
    scaled=delta/np.maximum(1.0,np.abs(source))
    max_abs=max(max_abs,float(delta.max()))
    max_scaled=max(max_scaled,float(scaled.max()))
    count+=len(source)
print("Compared points:",count)
print("Maximum absolute error:",max_abs)
print("Maximum error / max(1, |source|):",max_scaled)
print("Required scaled tolerance:",1e-5)
