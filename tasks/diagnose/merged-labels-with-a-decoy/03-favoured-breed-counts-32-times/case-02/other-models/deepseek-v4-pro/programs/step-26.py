# WHY: Run the network on more random inputs to see prediction distribution.
import numpy as np
data = np.load('/work/pass_2.npz')
outputs = data['source__outputs']
preds = np.argmax(outputs, axis=1)
print("Batch 0 predictions:", preds)
unique, counts = np.unique(preds, return_counts=True)
print(dict(zip(unique, counts)))

# Also run batch 1 (already done) and batch 2,3
