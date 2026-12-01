# WHY: Analyze the source outputs, pooled, and fc1 activations from pass 1
import numpy as np

data = np.load('/work/pass_1.npz')
outputs = data['source__outputs']  # (16, 20)
pooled = data['source__pooled']    # (16, 128)
fc1 = data['source__fc1']          # (16, 128)

print("Outputs shape:", outputs.shape)
print("Pooled shape:", pooled.shape)
print("fc1 shape:", fc1.shape)

# Let's see the distribution of h values
print("\nfc1 stats per sample (min, mean, max, fraction zero):")
for i in range(16):
    h = fc1[i]
    nonzero = np.mean(h > 0)
    print(f"  {i}: min={h.min():.4f}, mean={h.mean():.4f}, max={h.max():.4f}, frac>0={nonzero:.3f}")

# Check outputs: which class predicted
pred = np.argmax(outputs, axis=1)
print("\nPredicted classes:", pred)

# For the logits, compute softmax to see confidence
def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

probs = softmax(outputs)
max_probs = np.max(probs, axis=1)
print("Max probabilities:", max_probs)

# Let's also compute the dot product between h and fc2_w rows
# output = h @ fc2_w.T + fc2_b
# So we can check the components.
# Let's see correlation between h and fc2_w rows?
print("\nAverage h vector norm:", np.mean(np.linalg.norm(fc1, axis=1)))
