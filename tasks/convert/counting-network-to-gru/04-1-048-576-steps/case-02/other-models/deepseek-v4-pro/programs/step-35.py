# WHY: Examine pass 5 outputs and states to see maximum values and understand delay line
import numpy as np

data = np.load('/work/pass_5.npz', allow_pickle=True)
outputs = data['source__outputs']
states = data['source__state']
print("Outputs shape:", outputs.shape)
print("States shape:", states.shape)

# Sequence 0: constant (1,1), x2=0.5 at t=0 only
print("Seq 0 outputs (first 20 steps):")
for t in range(20):
    print(f" t={t}: {outputs[0,t]}")
print("Seq 0 states (non-zero units):")
for t in range(20):
    h = states[0,t]
    nonz = np.where(h != 0)[0]
    vals = h[nonz]
    print(f" t={t}: {dict(zip(nonz, vals))}")

# Check max of outputs and states for seq 0
print("Seq 0 max output:", np.max(outputs[0]))
print("Seq 0 max state:", np.max(states[0]))
