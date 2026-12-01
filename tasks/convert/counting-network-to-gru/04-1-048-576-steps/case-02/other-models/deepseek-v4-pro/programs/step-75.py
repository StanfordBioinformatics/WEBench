# WHY: Load pass 7 data and analyze candidate2 error at t=0
import numpy as np

data = np.load('/work/pass_7.npz', allow_pickle=True)
source_out = data['source__outputs']
cand2_out = data['candidate2__outputs']
source_state = data['source__state']
cand2_state = data['candidate2__state']

print("Source output t=0:", source_out[0,0])
print("Cand2 output t=0:", cand2_out[0,0])
print("Diff:", source_out[0,0] - cand2_out[0,0])

# Check states at t=0
print("\nSource state non-zero at t=0:")
src_h = source_state[0,0]
nonz = np.where(src_h != 0)[0]
for i in nonz:
    print(f"  unit {i}: {src_h[i]}")
print("Cand2 state non-zero at t=0:")
c2_h = cand2_state[0,0]
nonz = np.where(c2_h != 0)[0]
for i in nonz:
    print(f"  unit {i}: {c2_h[i]}")
