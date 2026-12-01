# WHY: Quantify agreement using only outputs already returned by EXECUTE Pass 1;
# this neither runs a network nor fits any weights.
import numpy as np

with np.load("/work/pass_1.npz") as results:
    source = results["source__outputs"]
    target = results["answer__outputs"]

difference = target - source
print("Maximum absolute logit difference:", float(np.max(np.abs(difference))))
print("RMS logit difference:", float(np.sqrt(np.mean(difference**2))))
print("Relative RMS difference:", float(np.sqrt(np.mean(difference**2)) / 2.777888055906951))
print("Matching largest outputs:",
      int(np.sum(np.argmax(source, axis=1) == np.argmax(target, axis=1))),
      "of", source.shape[0])
