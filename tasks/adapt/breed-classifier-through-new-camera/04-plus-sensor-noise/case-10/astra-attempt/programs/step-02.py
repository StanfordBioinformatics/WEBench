# WHY: Inspect supplied camera parameters and weight statistics; no network is run.
import numpy as np
print("keys:", list(W.keys()))
for k in ("cam_mix", "cam_gain", "cam_gamma", "cam_blur", "cam_noise"):
    print(k, np.asarray(W[k]))
for k in W:
    if not k.startswith("cam_"):
        a = np.asarray(W[k])
        print(k, a.shape, "range", (a.min(), a.max()),
              "rms", np.sqrt(np.mean(a*a)))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
