# WHY: Measure agreement from EXECUTE results; this does not run a network.
import numpy as np

with np.load("/work/pass_1.npz") as results:
    source = results["source__outputs"]
    target = results["answer__outputs"]
    print("Maximum absolute logit error:", np.max(np.abs(source - target)))
    print("Matching classes:", np.count_nonzero(
        source.argmax(axis=1) == target.argmax(axis=1)
    ), "/", source.shape[0])
