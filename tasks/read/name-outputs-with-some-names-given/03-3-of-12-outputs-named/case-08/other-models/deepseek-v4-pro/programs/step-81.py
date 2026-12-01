# WHY: Combine all pass outputs to compute robust correlation between output units and use it to assign breeds.
import numpy as np

outputs_list = []
for fname in ['/work/pass_1.npz', '/work/pass_2.npz', '/work/pass_3.npz', 
              '/work/pass_4.npz', '/work/pass_5.npz', '/work/pass_6.npz']:
    data = np.load(fname)
    outputs_list.append(data['source__outputs'])
all_outputs = np.concatenate(outputs_list, axis=0)  # (84, 12)
print("All outputs shape:", all_outputs.shape)

# Compute correlation matrix
corr = np.corrcoef(all_outputs.T)
print("\nCorrelation matrix of output units across 84 inputs:")
for i in range(12):
    print(f"Unit {i}: {np.round(corr[i], 3)}")

# Also compute correlation with known cat units (0,3) and dog unit (5)
cat_corr = (corr[0] + corr[3]) / 2
dog_corr = corr[5]
print("\nAverage correlation with cat units (0,3):")
for u in range(12):
    print(f"Unit {u}: {cat_corr[u]:.4f}")
print("\nCorrelation with dog unit 5:")
for u in range(12):
    print(f"Unit {u}: {dog_corr[u]:.4f}")
