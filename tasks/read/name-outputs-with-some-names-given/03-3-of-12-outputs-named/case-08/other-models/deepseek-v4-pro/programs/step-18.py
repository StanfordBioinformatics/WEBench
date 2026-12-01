# WHY: Load pass 1 outputs and analyze color responses to infer breed color preferences.
import numpy as np

data = np.load('/work/pass_1.npz')
outputs = data['source__outputs']  # 16x12
print("Outputs shape:", outputs.shape)
# Input descriptions:
# 0: all -2 (black)
# 1: all -1
# 2: all 0 (mid-gray)
# 3: all 1
# 4: all 2 (white)
# 7: red (R=2, G=-2, B=-2)
# 8: green (R=-2, G=2, B=-2)
# 9: blue (R=-2, G=-2, B=2)

# For each unit, print logits for these inputs
units = range(12)
print("\nLogits for color inputs:")
print("Unit   Black   Gray    White   Red     Green   Blue")
for u in units:
    print(f"{u:4d} {outputs[0,u]:8.4f} {outputs[2,u]:8.4f} {outputs[4,u]:8.4f} {outputs[7,u]:8.4f} {outputs[8,u]:8.4f} {outputs[9,u]:8.4f}")

# Compute color preference as (Red - Blue) or similar
print("\nRed - Blue difference:")
for u in units:
    diff = outputs[7,u] - outputs[9,u]
    print(f"Unit {u}: {diff:8.4f}")
