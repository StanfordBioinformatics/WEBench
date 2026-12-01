# WHY: Analyze pass 6 logits and run flip2 (no first layer edit) on rand8.
import numpy as np

# Analyze pass 6
data6 = np.load('/work/pass_6.npz')
logits6 = data6['answer_flip2_bias__outputs']
preds6 = np.argmax(logits6, axis=1)
print("Pass 6 predictions:", preds6)
print("Pass 6 mean logits:", np.mean(logits6, axis=0))
