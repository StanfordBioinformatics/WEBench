# WHY: Check unit 0 in seq2 and seq3 from pass_5
import numpy as np

data = np.load('/work/pass_5.npz')
state = data['source__state']  # [4, 200, 48]
outputs = data['source__outputs']

# Seq2 is index 2: x0=1, x1=-1
print("Seq2 (1,-1): unit 0 and 32 first 30 steps:")
print("t | u0 | u32 | output3")
for t in range(30):
    print(f"{t:2d} | {state[2,t,0]:.4f} | {state[2,t,32]:.4f} | {outputs[2,t,3]:.4f}")

print("\nSeq0 (-1,-1):")
for t in range(30):
    print(f"{t:2d} | {state[0,t,0]:.4f} | {state[0,t,32]:.4f} | {outputs[0,t,3]:.4f}")

print("\nSeq1 (-1,1):")
for t in range(30):
    print(f"{t:2d} | {state[1,t,0]:.4f} | {state[1,t,32]:.4f} | {outputs[1,t,3]:.4f}")

print("\nSeq3 (1,1):")
for t in range(30):
    print(f"{t:2d} | {state[3,t,0]:.4f} | {state[3,t,32]:.4f} | {outputs[3,t,3]:.4f}")
