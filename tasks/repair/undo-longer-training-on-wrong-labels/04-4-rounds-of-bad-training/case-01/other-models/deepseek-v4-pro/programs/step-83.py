# WHY: Analyze pass 9 logits for answer_v1 to see prediction diversity.
import numpy as np

pass9 = np.load('/work/pass_9.npz')
logits_v1 = pass9['answer_v1__outputs']
preds = np.argmax(logits_v1, axis=1)
print("Predictions v1:", preds)
print("Mean logits v1:", np.mean(logits_v1, axis=0))
# Also load source predictions for comparison
pass2 = np.load('/work/pass_2.npz')
src = pass2['source__outputs']
print("Source predictions:", np.argmax(src, axis=1))
