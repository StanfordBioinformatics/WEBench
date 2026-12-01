# WHY: Analyze pass 9 outputs (candidate with flip, project target off sources, rescale, effective bias median).
import numpy as np
data = np.load('/work/pass_9.npz')
outputs = data['answer__outputs']  # 16x12
preds = np.argmax(outputs, axis=1)
print("Predictions pass 9:", preds)
print("Mean logits pass 9:", np.mean(outputs, axis=0))
