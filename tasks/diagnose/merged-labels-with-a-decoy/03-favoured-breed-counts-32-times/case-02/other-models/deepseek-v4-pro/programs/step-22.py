# WHY: Count predictions from the first random batch (already in pass_2.npz) to see class distribution.
import numpy as np

data = np.load('/work/pass_2.npz')
outputs = data['source__outputs']  # (16, 12)
preds = np.argmax(outputs, axis=1)
print("Predictions batch 0:")
for p in preds:
    print(p, end=' ')
print()
unique, counts = np.unique(preds, return_counts=True)
print(dict(zip(unique, counts)))
