# WHY: copy the chosen candidate to /work/answer.npz and run final check
import numpy as np
import shutil

shutil.copy('/work/candidate_final3.npz', '/work/answer.npz')
print("Copied candidate_final3.npz to answer.npz")

# Quick verify
data = np.load('/work/answer.npz')
for key in ['U1','V1','U2','V2']:
    print(f"{key}: {data[key].shape}, finite={np.all(np.isfinite(data[key]))}, max_abs={np.max(np.abs(data[key]))}")
