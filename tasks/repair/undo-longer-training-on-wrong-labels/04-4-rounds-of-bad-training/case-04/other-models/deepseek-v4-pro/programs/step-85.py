# WHY: Analyze pass 11 outputs.
import numpy as np
data = np.load('/work/pass_11.npz')
out = data['answer__outputs']  # 16x12
preds = np.argmax(out, axis=1)
print("Predictions:", preds)
print("Mean logits:", np.mean(out, axis=0))
# Also print the max logit for each
max_logits = np.max(out, axis=1)
print("Max logits:", max_logits)
