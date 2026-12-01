# WHY: Check candidate3 on a longer test sequence to see error behavior
import numpy as np

data = np.load('/work/pass_8.npz', allow_pickle=True)
source_out = data['source__outputs']
cand3_out = data['candidate3__outputs']

diff = np.abs(source_out - cand3_out)
max_diff = np.max(diff)
print(f"Max absolute difference: {max_diff}")
print(f"First step with diff > 1e-4: t={np.where(diff[0].max(axis=1) > 1e-4)[0][0] if np.any(diff > 1e-4) else 'none'}")
# Check which output channel has largest error
for j in range(4):
    print(f"  Output {j}: max diff = {np.max(diff[0,:,j]):.6f}")
