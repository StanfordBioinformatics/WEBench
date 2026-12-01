# WHY: Load pass 1 results and analyze typical ranges of fc1 activations, pooled features, and logits.
import numpy as np
data = np.load('/work/pass_1.npz')
source_outputs = data['source__outputs']  # (8,20)
source_pooled = data['source__pooled']    # (8,128)
source_fc1 = data['source__fc1']          # (8,128)

print("source_outputs shape:", source_outputs.shape)
print("source_pooled shape:", source_pooled.shape)
print("source_fc1 shape:", source_fc1.shape)

# Print first sample logits
print("\nFirst sample (black image, -2) logits:")
print(source_outputs[0])
print("Predicted class:", np.argmax(source_outputs[0]))
print("Logits range:", source_outputs.min(), source_outputs.max())

# Print fc1 stats
print("\nfc1 activations for first sample:")
print("  min:", source_fc1[0].min(), "max:", source_fc1[0].max(), "mean:", source_fc1[0].mean())
print("  number of zeros:", np.sum(source_fc1[0]==0))

# Across all samples
print("\nfc1 activations across all samples: min, max, mean, median")
print("  min:", source_fc1.min(), "max:", source_fc1.max(), "mean:", source_fc1.mean(), "median:", np.median(source_fc1))

# Also check if fc1 has any sparsity pattern
print("Fraction of fc1 > 0:", (source_fc1 > 0).mean())
print("Fraction of fc1 == 0:", (source_fc1 == 0).mean())

# Pooled features stats
print("\nPooled features stats:")
print("  min:", source_pooled.min(), "max:", source_pooled.max(), "mean:", source_pooled.mean())
