# WHY: Analyze constant-input logits to see which classes dominate.
import numpy as np
outputs = np.load('/work/pass_1.npz')['source__outputs']
vals = np.linspace(-2, 2, 16)
print("v, argmax, logits of argmax, and logits of classes in each group")
for i, v in enumerate(vals):
    logits = outputs[i]
    max_idx = np.argmax(logits)
    print(f"v={v:.3f}: max class {max_idx} (logit {logits[max_idx]:.2f})")
    # Show logits for group A, B, C
    print(f"  A: {logits[[0,1,5,11]]}")
    print(f"  B: {logits[[2,3,7,8]]}")
    print(f"  C: {logits[[4,6,9,10]]}")
