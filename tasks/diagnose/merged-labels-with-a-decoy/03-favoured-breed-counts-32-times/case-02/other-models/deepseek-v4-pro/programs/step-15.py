# WHY: Compute softmax of logits at g=0 to see prior biases.
import numpy as np

logits0 = np.array([-0.0277, 0.0329, -0.2642, -0.1061, -0.1107, -0.2535, -0.2713, 0.0142, -0.0836, 0.2160, -0.0775, 0.0214])
softmax0 = np.exp(logits0) / np.sum(np.exp(logits0))
for i, p in enumerate(softmax0):
    print(f"  Unit {i}: {p:.4f}")
