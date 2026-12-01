# WHY: Measure errors using EXECUTE results only; no network evaluation or fitting.
import numpy as np

with np.load("/work/pass_1.npz") as results:
    source = results["source__outputs"]
    target = results["answer__outputs"]

difference = target - source
print("Maximum absolute logit error:", float(np.max(np.abs(difference))))
print("Relative RMS logit error:",
      float(np.sqrt(np.mean(difference**2)) / 2.6455384546558784))
print("Matching largest-output indices:",
      int(np.sum(np.argmax(source, axis=1) == np.argmax(target, axis=1))),
      "of", len(source))
