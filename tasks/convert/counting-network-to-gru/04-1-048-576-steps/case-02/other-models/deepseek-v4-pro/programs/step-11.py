# WHY: Load previous pass results and analyze hidden states
import numpy as np

data = np.load('/work/pass_1.npz', allow_pickle=True)
print("Keys:", list(data.keys()))
outputs = data['source__outputs']
states = data['source__state']
print("Outputs shape:", outputs.shape)
print("States shape:", states.shape)
print("Outputs:")
print(outputs)
print("\nStates step 0:")
print(states[0,0])
print("\nStates step 1:")
print(states[0,1])
print("\nStates step 2:")
print(states[0,2])
print("\nStates step 3:")
print(states[0,3])
