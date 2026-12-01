# WHY: Load the source outputs and activations for the random inputs.
import numpy as np
data = np.load('/work/pass_1.npz')
source_outputs = data['source__outputs']  # (16, 20)
source_pooled = data['source__pooled']     # (16, 128)
source_fc1 = data['source__fc1']           # (16, 128)
print("source_outputs shape:", source_outputs.shape)
print("source_pooled shape:", source_pooled.shape)
print("source_fc1 shape:", source_fc1.shape)
# Check a few outputs
print("source outputs for first input:")
print(source_outputs[0])
print("argmax:", np.argmax(source_outputs[0]))
print("fc1 stats: min", source_fc1.min(), "max", source_fc1.max(), "sparsity:", (source_fc1 == 0).mean())
