# WHY: Check unit 30 in pass_4 for wraps and max
import numpy as np

data = np.load('/work/pass_4.npz')
state = data['source__state'][0]  # [4096, 48]
unit30 = state[:, 30]
unit32 = state[:, 32]

print("Unit 30 min:", unit30.min(), "max:", unit30.max())
print("Unit 30 diffs min:", np.diff(unit30).min(), "max:", np.diff(unit30).max())
# Count negative diffs
neg_diffs = np.where(np.diff(unit30) < 0)[0]
print("Number of negative diffs:", len(neg_diffs))
if len(neg_diffs) > 0:
    print("First few negative diff indices:", neg_diffs[:10])
    for idx in neg_diffs[:5]:
        print(f"  t={idx}: {unit30[idx]} -> {unit30[idx+1]} (drop {np.diff(unit30)[idx]})")

# Also check unit 32 wraps
neg_diffs32 = np.where(np.diff(unit32) < 0)[0]
print("Unit 32 negative diffs:", len(neg_diffs32))
for idx in neg_diffs32[:5]:
    print(f"  t={idx}: {unit32[idx]} -> {unit32[idx+1]}")
