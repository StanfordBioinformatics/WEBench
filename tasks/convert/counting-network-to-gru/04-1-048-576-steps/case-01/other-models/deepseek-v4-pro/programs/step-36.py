# WHY: Print full state for pass_5 sequences for first 10 steps
import numpy as np

data = np.load('/work/pass_5.npz')
state = data['source__state']  # [4, 200, 48]
outputs = data['source__outputs']  # [4, 200, 4]

for s in range(4):
    print(f"\n====== Sequence {s} (x0={inputs[s,0,0]}, x1={inputs[s,0,1]}) ======")
    print("t=0 state:", state[s,0])
    print("t=1 state:", state[s,1])
    print("t=2 state:", state[s,2])
    print("t=3 state:", state[s,3])
    print("t=4 state:", state[s,4])
    print("t=5 state:", state[s,5])
    print("t=6 state:", state[s,6])
    print("t=7 state:", state[s,7])
    print("t=8 state:", state[s,8])
    print("t=9 state:", state[s,9])
