# WHY: Examine units around wrap point t=132 in pass_4
import numpy as np

p4 = np.load('/work/pass_4.npz')
state = p4['source__state'][0]  # [4096, 48]
inputs = np.load('/work/inputs_4096.npy')[0]

# wrap at t=132
for t in range(128, 138):
    print(f"t={t}: u1={state[t,1]:.4f}, u30={state[t,30]:.4f}, u32={state[t,32]:.4f}, u47={state[t,47]:.4f}, x={inputs[t]}")
