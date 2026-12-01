# WHY: Measure numerical error and class agreement using only saved EXECUTE outputs.
import numpy as np

with np.load("/work/pass_1.npz") as result:
    print("Result keys:", result.files)
    source = result["source__outputs"]
    target = result["answer__outputs"]

delta = target - source
print("Maximum absolute logit error:", np.max(np.abs(delta)))
print("RMS logit error:", np.sqrt(np.mean(delta**2)))
print("Relative RMS error:", np.sqrt(np.mean(delta**2)) / 2.140378189708433)
print("Matching largest outputs:",
      np.count_nonzero(np.argmax(source, axis=1) == np.argmax(target, axis=1)),
      "of", len(source))
