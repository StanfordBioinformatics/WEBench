# WHY: Load pass 4 results and analyze the cycle sequence (seq index 4) to identify state machine
import numpy as np

data = np.load('/work/pass_4.npz', allow_pickle=True)
states = data['source__state']
outputs = data['source__outputs']

# Sequence 4 is the cycle: (1,1), (1,-1), (-1,1), (-1,-1) repeating
seq_idx = 4
print("Outputs for cycle sequence:")
print(outputs[seq_idx])
print("\nNon-zero states at each step:")
for t in range(8):
    h = states[seq_idx, t]
    nonz = np.where(h != 0)[0]
    vals = h[nonz]
    # sort by index
    order = np.argsort(nonz)
    print(f" t={t}: units {list(nonz[order])} values {list(vals[order])}")
