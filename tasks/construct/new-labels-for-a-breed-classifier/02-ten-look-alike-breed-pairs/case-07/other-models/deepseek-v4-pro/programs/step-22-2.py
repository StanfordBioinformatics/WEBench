# WHY: Examine the source logits for the first random input to understand why simple average fails.
import numpy as np

data = np.load('/work/pass_1.npz')
src_out = data['source__outputs']  # (8,20)
print("Input 0 source logits:")
for i in range(20):
    print(f"  {i:2d}: {src_out[0,i]:.4f}")
print("\nInput 0 simple candidate logits:")
ans_out = data['answer__outputs']
print(ans_out[0])

# Also print the average of each pair
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
print("\nAverage logits per pair (plus log(2)=0.693):")
for c, (i,j) in enumerate(pairs):
    avg = (src_out[0,i] + src_out[0,j]) / 2.0 + np.log(2)
    print(f"Class {c} ({i},{j}): avg={avg:.4f}, z_i={src_out[0,i]:.4f}, z_j={src_out[0,j]:.4f}")
