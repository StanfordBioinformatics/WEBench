# WHY: Measure numerical differences using only outputs returned by EXECUTE.
import numpy as np

with np.load("/work/pass_1.npz") as results:
    source = results["source__outputs"]
    target = results["answer__outputs"]

difference = target - source
print("Maximum absolute logit difference:", float(np.max(np.abs(difference))))
print("RMS logit difference:", float(np.sqrt(np.mean(difference**2))))
print("Relative RMS:", float(np.sqrt(np.mean(difference**2)) / 3.0045987948590565))
print("Argmax agreement:", int(np.sum(np.argmax(source, axis=1) ==
                                      np.argmax(target, axis=1))), "/", len(source))
