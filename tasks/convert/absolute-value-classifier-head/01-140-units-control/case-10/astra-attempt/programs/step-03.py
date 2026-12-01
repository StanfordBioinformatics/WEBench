# WHY: Measure differences in saved EXECUTE results only; no network runs or fitting.
import numpy as np

with np.load("/work/pass_1.npz") as result:
    src = result["source__outputs"]
    dst = result["answer__outputs"]
    delta = dst - src
    print("Maximum absolute logit error:", float(np.max(np.abs(delta))))
    print("RMS logit error:", float(np.sqrt(np.mean(delta**2))))
    print("Relative RMS error:", float(np.sqrt(np.mean(delta**2)) / 2.4444730404703066))
    print("Class agreement:", int(np.sum(np.argmax(src, axis=1) == np.argmax(dst, axis=1))), "/", len(src))
