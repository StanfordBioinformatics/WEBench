# WHY: Measure numerical error using only outputs already returned by EXECUTE Pass 1.
import numpy as np

with np.load("/work/pass_1.npz") as p:
    source = p["source__outputs"]
    target = p["answer__outputs"]

error = target - source
print("Maximum absolute logit error:", float(np.max(np.abs(error))))
print("RMS logit error:", float(np.sqrt(np.mean(error**2))))
print("Relative RMS:", float(np.sqrt(np.mean(error**2)) / 2.696576195974192))
print("Class agreement:", int(np.sum(np.argmax(source, axis=1) ==
                                     np.argmax(target, axis=1))), "/", len(source))
