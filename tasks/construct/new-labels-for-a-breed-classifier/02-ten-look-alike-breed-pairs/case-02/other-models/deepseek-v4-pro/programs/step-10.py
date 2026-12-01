# WHY: Evaluate the sum candidate on the 20 original weight vectors (as if they were h) to see if it classifies them correctly.
import numpy as np

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)

# Define the 10 classes and the breed-to-class mapping
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
breed_to_class = {}
for c, (i, j) in enumerate(pairs):
    breed_to_class[i] = c
    breed_to_class[j] = c

# Load the sum candidate
cand = np.load('/work/answer.npz')
new_w = cand['new_fc2_w']  # (10, 128)
new_b = cand['new_fc2_b']  # (10,)

# Compute logits for each of the 20 weight vectors
logits = new_w @ fc2_w.T + new_b[:, None]  # (10, 20)
pred_classes = np.argmax(logits, axis=0)  # (20,)
true_classes = np.array([breed_to_class[i] for i in range(20)])
accuracy = np.mean(pred_classes == true_classes)
print("Sum candidate accuracy on 20 weight vectors:", accuracy)
print("Predictions:", pred_classes)
print("True classes:", true_classes)
