# WHY: Quantify verification differences using only logits already returned by EXECUTE.
import numpy as np

with np.load("/work/pass_1.npz") as results:
    source = results["source__outputs"][:4]
    adapted = results["answer__outputs"][4:8]

print("Maximum paired logit difference:", np.max(np.abs(source - adapted)))
print("Matching synthetic predictions:",
      np.sum(np.argmax(source, axis=1) == np.argmax(adapted, axis=1)), "of 4")
