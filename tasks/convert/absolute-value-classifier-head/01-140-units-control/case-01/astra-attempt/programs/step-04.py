# WHY: Measure discrepancies in saved EXECUTE results; this neither runs a network nor fits weights.
import numpy as np

with np.load("/work/pass_1.npz") as p:
    source = p["source__outputs"]
    target = p["answer__outputs"]

delta = target - source
print("Maximum absolute logit difference:", float(np.max(np.abs(delta))))
print("RMS logit difference:", float(np.sqrt(np.mean(delta**2))))
print("Relative RMS:", float(np.sqrt(np.mean(delta**2)) / 2.722005621256529))
print("Argmax agreements:", int(np.sum(np.argmax(source, axis=1) == np.argmax(target, axis=1))), "of", len(source))
