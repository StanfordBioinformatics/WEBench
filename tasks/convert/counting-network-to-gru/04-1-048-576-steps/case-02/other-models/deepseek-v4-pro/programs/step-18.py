# WHY: Analyze pass 4 results to identify unit roles
import numpy as np

data = np.load('/work/pass_4.npz', allow_pickle=True)
outputs = data['source__outputs']
states = data['source__state']
print("Outputs shape:", outputs.shape)
print("States shape:", states.shape)

# For each sequence, print the states at each step and see which units change
# Sequence 0: constant (1,1,0) -> outputs all 1 for output0
print("\n--- Sequence 0: (1,1,0) constant ---")
print("Outputs 0:", outputs[0,:,0])
for t in range(8):
    nonz = np.where(states[0,t] != 0)[0]
    print(f" t={t}: non-zero units: {list(nonz)} values: {states[0,t,nonz]}")

# Sequence 1: constant (1,-1,0) -> output0 all 0
print("\n--- Sequence 1: (1,-1,0) constant ---")
print("Outputs 1:", outputs[1,:,0])
for t in range(8):
    nonz = np.where(states[1,t] != 0)[0]
    print(f" t={t}: non-zero units: {list(nonz)} values: {states[1,t,nonz]}")

# Sequence 2: constant (-1,1,0) -> output0 alternates 0,1,0,1...
print("\n--- Sequence 2: (-1,1,0) constant ---")
print("Outputs 2:", outputs[2,:,0])
for t in range(8):
    nonz = np.where(states[2,t] != 0)[0]
    print(f" t={t}: non-zero units: {list(nonz)} values: {states[2,t,nonz]}")

# Sequence 3: constant (-1,-1,0) -> output0 alternates -1,1,-1,1...
print("\n--- Sequence 3: (-1,-1,0) constant ---")
print("Outputs 3:", outputs[3,:,0])
for t in range(8):
    nonz = np.where(states[3,t] != 0)[0]
    print(f" t={t}: non-zero units: {list(nonz)} values: {states[3,t,nonz]}")
