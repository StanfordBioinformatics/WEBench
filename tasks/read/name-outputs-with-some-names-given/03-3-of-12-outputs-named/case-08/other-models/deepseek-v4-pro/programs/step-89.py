# WHY: Examine specific pass_6 outputs for group C units.
import numpy as np
data = np.load('/work/pass_6.npz')
outputs = data['source__outputs']
print("Unit 10 logits for inputs 6-11:")
for i in range(6, 12):
    print(f"  input {i}: {outputs[i, 10]:.4f}")
print("Unit 11 logits for inputs 6-11:")
for i in range(6, 12):
    print(f"  input {i}: {outputs[i, 11]:.4f}")
print("Unit 9 logits for inputs 6-11:")
for i in range(6, 12):
    print(f"  input {i}: {outputs[i, 9]:.4f}")
