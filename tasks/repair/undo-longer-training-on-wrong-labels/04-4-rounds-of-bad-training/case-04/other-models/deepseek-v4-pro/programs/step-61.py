# WHY: Analyze pass 8 logits.
import numpy as np
data = np.load('/work/pass_8.npz')
out = data['answer__outputs']
preds = np.argmax(out, axis=1)
print("Predictions pass 8:", preds)
print("Mean logits pass 8:", np.mean(out, axis=0))
