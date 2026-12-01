# WHY: Check pass 7 results to evaluate candidate2 error
import numpy as np

data = np.load('/work/pass_7.npz', allow_pickle=True)
source_out = data['source__outputs']
cand2_out = data['candidate2__outputs']
print("Source output shape:", source_out.shape)
print("Candidate2 output shape:", cand2_out.shape)

diff = np.abs(source_out - cand2_out)
print("Max absolute difference:", np.max(diff))
print("Mean absolute difference:", np.mean(diff))
# Find first step where diff > 1e-4
exceed = diff > 1e-4
if np.any(exceed):
    first = np.where(exceed)[1][0]  # step index
    print(f"First step exceeding 1e-4: t={first}")
    print(f"At that step, source={source_out[0,first]}, cand2={cand2_out[0,first]}")
    print(f"Diff={diff[0,first]}")
else:
    print("All errors within 1e-4!")
