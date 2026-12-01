# WHY: Check unit30 around wrap points of unit32 in pass_4
import numpy as np

data = np.load('/work/pass_4.npz')
state = data['source__state'][0]  # [4096, 48]
unit30 = state[:, 30]
unit32 = state[:, 32]

# find wrap indices of unit32
d32 = np.diff(unit32)
wrap_idx = np.where(d32 < 0)[0]
print("Wrap indices:", wrap_idx[:10])
for idx in wrap_idx[:5]:
    print(f"Wrap at t={idx}: unit32 {unit32[idx]:.1f} -> {unit32[idx+1]:.1f}")
    print(f"  unit30 at t={idx}: {unit30[idx]:.1f}, t={idx+1}: {unit30[idx+1]:.1f}")
    # check if unit30 changed
    print(f"  unit30 diff across wrap: {unit30[idx+1] - unit30[idx]:.1f}")
    # also check unit30 at steps before and after
    for t in range(max(0,idx-2), min(4096, idx+4)):
        print(f"  t={t}: u30={unit30[t]:.1f}, u32={unit32[t]:.1f}")
