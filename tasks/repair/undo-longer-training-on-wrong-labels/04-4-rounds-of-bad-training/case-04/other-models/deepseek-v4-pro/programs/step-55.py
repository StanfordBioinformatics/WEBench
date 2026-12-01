# WHY: Verify predictions of pass 7 candidate.
import numpy as np
data = np.load('/work/pass_7.npz')
outputs = data['answer__outputs']  # 16x12
preds = np.argmax(outputs, axis=1)
print("Predictions pass 7 candidate:", preds)
# Also print the max logit value for each image
max_logits = np.max(outputs, axis=1)
print("Max logits:", max_logits)
# Print the logits for the first image
print("Logits for image 0:", outputs[0])
