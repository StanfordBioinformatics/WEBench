# WHY: Analyze predictions from batch 0 and 1.
import numpy as np

for b in [0,1]:
    data = np.load(f'/work/pass_{b+2}.npz')
    outputs = data['source__outputs']
    preds = np.argmax(outputs, axis=1)
    unique, counts = np.unique(preds, return_counts=True)
    print(f"Batch {b}: {dict(zip(unique, counts))}")
    # also mean logits
    mean_logits = np.mean(outputs, axis=0)
    for i, val in enumerate(mean_logits):
        print(f"  {i}: {val:.4f}")
    print()
