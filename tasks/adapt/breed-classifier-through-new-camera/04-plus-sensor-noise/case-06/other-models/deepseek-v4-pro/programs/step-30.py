# WHY: Analyze pass 6 results to see source's predicted classes on original vs camera images, and run candidate3 on small_pair.
import numpy as np

pass6 = np.load('/work/pass_6.npz')
src_out = pass6['source__outputs']  # shape (8,12)
for i in range(8):
    logits = src_out[i]
    pred = np.argmax(logits)
    print(f"Image {i}: class {pred}, logits range [{logits.min():.2f}, {logits.max():.2f}]")
# First 4 are original (indices 0-3), next 4 are camera (4-7).
