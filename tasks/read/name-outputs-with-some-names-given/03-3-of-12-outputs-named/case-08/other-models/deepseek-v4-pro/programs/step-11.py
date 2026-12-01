# WHY: Analyze outputs from pass 1 to see patterns among units and infer breed mapping.
import numpy as np

data = np.load('/work/pass_1.npz')
outputs = data['source__outputs']  # 16x12
print("Outputs shape:", outputs.shape)

# Correlation matrix across the 16 inputs
corr = np.corrcoef(outputs.T)
print("\nCorrelation matrix of outputs across 16 test inputs:")
print(np.round(corr, 3))

# Also compute mean and std of each unit
mean_out = np.mean(outputs, axis=0)
std_out = np.std(outputs, axis=0)
for i in range(12):
    print(f"Unit {i}: mean={mean_out[i]:.4f}, std={std_out[i]:.4f}")

# Let's see the responses to specific inputs: e.g., input 0 (all -2), input 4 (all 2)
print("\nLogits for input 0 (all -2):")
print(outputs[0])
print("\nLogits for input 4 (all 2):")
print(outputs[4])
