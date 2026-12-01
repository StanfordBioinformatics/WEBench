# WHY: Load h from pass_2 and compute source logits and predicted breeds.
import numpy as np

data = np.load('/work/pass_2.npz')
h = data['source__fc1']  # (16, 128)
print("h shape:", h.shape)

fc2_w = np.array(W['fc2_w'], dtype=np.float32)  # use float32 to match source
fc2_b = np.array(W['fc2_b'], dtype=np.float32)
# Compute logits in float32
logits = h.astype(np.float32) @ fc2_w.T + fc2_b
print("Logits shape:", logits.shape)
print("Logits min, max:", logits.min(), logits.max())
print("Logits mean:", logits.mean())

pred_breeds = np.argmax(logits, axis=1)
print("Predicted breeds:", pred_breeds)
print("Max logit values:", np.max(logits, axis=1))

# Also compute softmax to see probabilities
exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
print("Max probability per sample:", np.max(probs, axis=1))

# Check norms of h
print("h norms:", np.linalg.norm(h, axis=1))
