# WHY: Verify the output computation from state and V,c to ensure we understand correctly
import numpy as np

data = np.load('/work/pass_4.npz', allow_pickle=True)
outputs = data['source__outputs']
states = data['source__state']

# For sequence 1 (1,-1,0) at t=1, compute V*h + c
h = states[1, 1]  # shape (52,)
source_V = W['V']
source_c = W['c']
y_comp = source_V @ h + source_c
print("Computed y for seq1 t=1:", y_comp)
print("Actual y:", outputs[1, 1])
print("h non-zero indices:", np.where(h != 0)[0])
print("h non-zero values:", h[h != 0])
# Also check if there are any other non-zero units not shown (maybe very small)
print("h min positive:", h[h > 0].min() if np.any(h > 0) else 'none')
print("h max negative:", h[h < 0].max() if np.any(h < 0) else 'none')
