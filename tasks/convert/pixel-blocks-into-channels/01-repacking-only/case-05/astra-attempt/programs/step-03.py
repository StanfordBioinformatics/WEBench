# WHY: Measure differences in saved EXECUTE outputs; do not run networks or fit weights.
import numpy as np

with np.load("/work/pass_1.npz") as results:
    source = results["source__outputs"]
    target = results["answer__outputs"]

print("Maximum absolute logit error:", np.max(np.abs(source - target)))
print("Class agreement:", np.count_nonzero(
    np.argmax(source, axis=1) == np.argmax(target, axis=1)
), "/", len(source))
