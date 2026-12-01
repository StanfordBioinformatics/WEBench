# WHY: Analyze unit 32 behavior: find steps where it decreases and the context
import numpy as np

data = np.load('/work/pass_3.npz')
state = data['source__state'][0]  # [1024, 48]
unit32 = state[:, 32]
# Find indices where diff < 0
diffs = np.diff(unit32)
neg_idx = np.where(diffs < 0)[0]
print("Indices with negative diff:", neg_idx)
for idx in neg_idx:
    print(f"  t={idx}: {unit32[idx]} -> {unit32[idx+1]} (drop of {diffs[idx]})")

# Also look at unit 0, which also has 65 values and max 15.875
unit0 = state[:, 0]
print("\nUnit 0 first 50:", unit0[:50])
print("Unit 0 diffs positive:", np.sum(np.diff(unit0) > 0), "negative:", np.sum(np.diff(unit0) < 0), "zero:", np.sum(np.diff(unit0) == 0))
