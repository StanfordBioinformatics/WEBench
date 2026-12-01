# WHY: Print biases and more details to understand the damage pattern.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
M = W['mislabel_matrix']

print("fc2_b:", fc2_b)
print("fc1_b (first 20):", fc1_b[:20])

# Check the logit scales: we can run a random input through the source network to see typical logit values.
# But we need EXECUTE for that. Let's do that in a separate block.
