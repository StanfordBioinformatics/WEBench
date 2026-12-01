# WHY: Copy the best candidate (candidate6, which scored 10/16 on batch 0-15) to /work/answer.npz for final submission.
import numpy as np
import shutil

shutil.copy('/work/candidate6.npz', '/work/answer.npz')
print("Copied candidate6.npz to answer.npz")

# Verify
ans = np.load('/work/answer.npz')
print("Keys:", list(ans.keys()))
print("conv1_w shape:", ans['conv1_w'].shape)
print("conv1_w min max:", ans['conv1_w'].min(), ans['conv1_w'].max())
print("conv1_b min max:", ans['conv1_b'].min(), ans['conv1_b'].max())
