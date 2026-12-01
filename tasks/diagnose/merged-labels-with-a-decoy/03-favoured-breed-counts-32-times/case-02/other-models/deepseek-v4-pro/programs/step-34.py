# WHY: Count predictions from all 4 random batches.
import numpy as np

all_preds = []
for b in range(4):
    data = np.load(f'/work/pass_{b+2}.npz')
    outputs = data['source__outputs']
    preds = np.argmax(outputs, axis=1)
    all_preds.extend(preds)
all_preds = np.array(all_preds)
unique, counts = np.unique(all_preds, return_counts=True)
print("Predictions across 64 random inputs:")
for u, c in zip(unique, counts):
    print(f"  Class {u}: {c}")
