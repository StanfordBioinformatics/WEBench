# WHY: Inspect supplied camera arrays and weight-only statistics to plan an analytic adaptation.
import numpy as np
print("Camera")
for k in ("cam_mix","cam_gain","cam_gamma","cam_blur"):
    print(k, np.asarray(W[k]))
print("Network weight statistics")
for k in W:
    if not k.startswith("cam_"):
        a=np.asarray(W[k])
        print(k, a.shape, "min/max",float(a.min()),float(a.max()),
              "mean/std",float(a.mean()),float(a.std()))
print("mix singular values",np.linalg.svd(np.asarray(W["cam_mix"]),compute_uv=False))
