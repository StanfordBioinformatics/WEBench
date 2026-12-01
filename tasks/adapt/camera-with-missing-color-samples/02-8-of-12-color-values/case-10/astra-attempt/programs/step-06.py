# WHY: Summarize the completed verification pass without changing or selecting weights.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
src = r["source__outputs"]
dst = r["answer__outputs"]
delta = dst[4:8] - src[:4]
print("Maximum absolute logit difference:", np.max(np.abs(delta)))
print("Matched predictions:", np.sum(np.argmax(dst[4:8],axis=1) ==
                                     np.argmax(src[:4],axis=1)), "of 4")
a = np.load("/work/answer.npz")
changed = [k for k in a.files if not np.array_equal(a[k], W[k])]
print("Changed arrays:", changed)
print("All arrays float64 and finite:",
      all(a[k].dtype == np.float64 and np.isfinite(a[k]).all() for k in a.files))
