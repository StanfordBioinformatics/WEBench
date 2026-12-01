# WHY: Examine outputs of M-LP candidate on random inputs to see predictions.
import numpy as np

data = np.load('/work/pass_3.npz')
outputs = data['answer_M_lp__outputs']  # (16,20)
fc1 = data['answer_M_lp__fc1']  # (16,128)

preds = np.argmax(outputs, axis=1)
print("Predicted classes (M-LP):", preds)
print("Outputs sample 0:", outputs[0])
print("Outputs sample 1:", outputs[1])

# Check if any source class is predicted (should not happen due to -M bias)
srcs = {15,16,18,7,5,10,12,9,8,4}
for i in range(16):
    if preds[i] in srcs:
        print(f"Sample {i}: predicted source {preds[i]} (bad)")
    else:
        print(f"Sample {i}: predicted {preds[i]}")
