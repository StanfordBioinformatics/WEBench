# WHY: Measure numerical discrepancies using only outputs returned by EXECUTE;
# no network is run here and no weights are fitted or changed.
import numpy as np

with np.load("/work/pass_1.npz") as result:
    source = result["source__outputs"]
    target = result["answer__outputs"]

delta = target - source
print("Maximum absolute logit error:", np.max(np.abs(delta)))
print("RMS logit error:", np.sqrt(np.mean(delta**2)))
print("Relative RMS:", np.sqrt(np.mean(delta**2)) / 2.46139150146327)
print("Class agreement:", np.count_nonzero(
    np.argmax(source, axis=1) == np.argmax(target, axis=1)
), "/", source.shape[0])
