# WHY: Measure numerical discrepancies using only outputs returned by EXECUTE pass 1; no network evaluation or fitting.
import numpy as np

with np.load("/work/pass_1.npz") as result:
    source = result["source__outputs"]
    target = result["answer__outputs"]
    diff = target - source
    print("Maximum absolute logit difference:", float(np.max(np.abs(diff))))
    print("RMS logit difference:", float(np.sqrt(np.mean(diff**2))))
    print("Relative RMS:", float(np.sqrt(np.mean(diff**2)) / 2.407997738145731))
    print("Largest-output agreement:", int(np.sum(np.argmax(source, axis=1) == np.argmax(target, axis=1))), "/", len(source))
